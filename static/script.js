// Elements for image upload and prediction
const dropZone = document.getElementById("drop-zone");
const imageInput = document.getElementById("image-input");
const fileInfo = document.getElementById("file-info");
const fileNameEl = document.getElementById("file-name");
const previewContainer = document.getElementById("preview-container");
const imagePreview = document.getElementById("image-preview");
const predictBtn = document.getElementById("predict-btn");
const clearBtn = document.getElementById("clear-btn");
const errorBox = document.getElementById("error-box");

const resultPlaceholder = document.getElementById("result-placeholder");
const resultBox = document.getElementById("result-box");
const predictedClassEl = document.getElementById("predicted-class");
const confidenceScoreEl = document.getElementById("confidence-score");
const probBarsEl = document.getElementById("prob-bars");
const predictionTimeEl = document.getElementById("prediction-time");
const historyBody = document.getElementById("history-body");

let selectedFile = null;

function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
}

function hideError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
}

const MAX_FILE_SIZE = 10 * 1024 * 1024;

// Reset uploaded image and result display
function resetSelection() {
    selectedFile = null;
    imageInput.value = "";
    fileInfo.classList.add("hidden");
    previewContainer.classList.add("hidden");
    imagePreview.src = "";
    resultBox.classList.add("hidden");
    resultPlaceholder.classList.remove("hidden");
    hideError();
}

function handleSelectedFile(file) {
    hideError();
    if (!file) {
        return;
    }

    const allowedTypes = ["image/jpeg", "image/png", "image/bmp", "image/webp"];
    const allowedExt = /\.(jpg|jpeg|png|bmp|webp)$/i;
    if (!allowedTypes.includes(file.type) && !allowedExt.test(file.name)) {
        resetSelection();
        showError("Unsupported file format. Please upload a JPG, JPEG, PNG, BMP, or WEBP image.");
        return;
    }

    // Check file size on client side (10 MB limit)
    if (file.size > MAX_FILE_SIZE) {
        resetSelection();
        showError("File is too large. Please upload an image under 10 MB.");
        return;
    }

    selectedFile = file;
    fileNameEl.textContent = file.name;
    fileInfo.classList.remove("hidden");

    const reader = new FileReader();
    reader.onload = function (e) {
        imagePreview.src = e.target.result;
        previewContainer.classList.remove("hidden");
    };
    reader.readAsDataURL(file);
}

dropZone.addEventListener("click", () => imageInput.click());

// Open file picker on Enter or Space for keyboard accessibility
dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        imageInput.click();
    }
});

// Prevent browser from opening files dropped outside the drop zone
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

imageInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
        handleSelectedFile(e.target.files[0]);
    }
});

dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
        handleSelectedFile(e.dataTransfer.files[0]);
    }
});

clearBtn.addEventListener("click", resetSelection);

function renderHistory(historyList) {
    if (!historyList || historyList.length === 0) {
        historyBody.innerHTML = '<tr><td colspan="4" class="empty-cell">No predictions made in this session yet.</td></tr>';
        return;
    }

    historyBody.innerHTML = historyList.map((item) => `
        <tr>
            <td>${escapeHtml(item.filename)}</td>
            <td><strong>${escapeHtml(item.predicted_class)}</strong></td>
            <td>${item.confidence.toFixed(2)}%</td>
            <td>${escapeHtml(item.timestamp)}</td>
        </tr>
    `).join("");
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

predictBtn.addEventListener("click", async () => {
    hideError();

    if (!selectedFile) {
        showError("Please upload a retina scan image first.");
        return;
    }

    const formData = new FormData();
    formData.append("image", selectedFile);

    predictBtn.disabled = true;
    predictBtn.textContent = "Predicting...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        // Parse JSON safely in case server returns an HTML error page (e.g. 413)
        let data = {};
        try {
            data = await response.json();
        } catch (parseErr) {
            data = {};
        }

        if (!response.ok) {
            showError(data.error || `Server error (${response.status})`);
            return;
        }

        resultPlaceholder.classList.add("hidden");
        resultBox.classList.remove("hidden");

        predictedClassEl.textContent = data.predicted_class;
        confidenceScoreEl.textContent = `${data.confidence.toFixed(2)}%`;
        predictionTimeEl.textContent = data.timestamp;

        // Render per-class probabilities
        probBarsEl.innerHTML = Object.entries(data.probabilities).map(([cls, pct]) => `
            <div class="prob-row">
                <div class="prob-row-top">
                    <span>${escapeHtml(cls)}</span>
                    <span>${pct.toFixed(2)}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width: ${pct}%"></div>
                </div>
            </div>
        `).join("");

        renderHistory(data.history);
    } catch (err) {
        showError("Could not connect to the local Flask server.");
    } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict Retinopathy";
    }
});

// Load session history on page load
fetch("/history")
    .then((res) => res.json())
    .then((data) => renderHistory(data.history))
    .catch(() => {});

// Charts using actual notebook evaluation metrics
if (typeof Chart === "undefined") {
    document.querySelectorAll(".chart-wrap").forEach((wrap) => {
        wrap.innerHTML = '<p class="table-note">Chart library not found (static/chart.umd.min.js)</p>';
    });
} else {
const modelCtx = document.getElementById("modelComparisonChart").getContext("2d");
new Chart(modelCtx, {
    type: "bar",
    data: {
        labels: ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"],
        datasets: [
            {
                label: "Simple CNN",
                data: [0.6906, 0.5898, 0.6012, 0.5828],
                backgroundColor: "#94a3b8"
            },
            {
                label: "MobileNetV2 Frozen",
                data: [0.8377, 0.8151, 0.7922, 0.8000],
                backgroundColor: "#60a5fa"
            },
            {
                label: "MobileNetV2 Fine-Tuned",
                data: [0.8415, 0.8150, 0.7961, 0.8025],
                backgroundColor: "#2563eb"
            }
        ]
    },
    options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
            y: {
                beginAtZero: true,
                max: 1.0
            }
        }
    }
});

const classCtx = document.getElementById("classPerformanceChart").getContext("2d");
new Chart(classCtx, {
    type: "bar",
    data: {
        labels: ["Class 0 (n=122)", "Class 1 (n=86)", "Class 2 (n=57)"],
        datasets: [
            {
                label: "Precision",
                data: [0.94, 0.74, 0.76],
                backgroundColor: "#60a5fa"
            },
            {
                label: "Recall",
                data: [0.98, 0.79, 0.61],
                backgroundColor: "#16a34a"
            },
            {
                label: "F1-Score",
                data: [0.96, 0.76, 0.68],
                backgroundColor: "#2563eb"
            }
        ]
    },
    options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
            y: {
                beginAtZero: true,
                max: 1.0
            }
        }
    }
});
}
