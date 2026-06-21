/**
 * PancreScan AI — Frontend Logic
 * Drag-and-drop upload, AJAX predictions, animated results
 */
document.addEventListener("DOMContentLoaded", () => {
    // ─── Elements ────────────────────────────────────────────
    const uploadZone = document.getElementById("upload-zone");
    const fileInput = document.getElementById("file-input");
    const previewContainer = document.getElementById("preview-container");
    const previewImage = document.getElementById("preview-image");
    const btnChange = document.getElementById("btn-change");
    const btnAnalyze = document.getElementById("btn-analyze");
    const loadingOverlay = document.getElementById("loading-overlay");
    const resultsSection = document.getElementById("results-section");
    const btnNewScan = document.getElementById("btn-new-scan");

    let selectedFile = null;

    // ─── Upload Zone Click ───────────────────────────────────
    if (uploadZone) {
        uploadZone.addEventListener("click", () => fileInput.click());
    }

    // ─── Drag and Drop ───────────────────────────────────────
    if (uploadZone) {
        ["dragenter", "dragover"].forEach(evt => {
            uploadZone.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                uploadZone.classList.add("dragover");
            });
        });

        ["dragleave", "drop"].forEach(evt => {
            uploadZone.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                uploadZone.classList.remove("dragover");
            });
        });

        uploadZone.addEventListener("drop", (e) => {
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFile(files[0]);
            }
        });
    }

    // ─── File Input Change ───────────────────────────────────
    if (fileInput) {
        fileInput.addEventListener("change", (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });
    }

    // ─── Handle File Selection ────────────────────────────────
    function handleFile(file) {
        const validTypes = ["image/png", "image/jpeg", "image/bmp", "image/tiff"];
        if (!validTypes.some(t => file.type.startsWith("image/"))) {
            alert("Please select a valid image file.");
            return;
        }

        selectedFile = file;

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            uploadZone.style.display = "none";
            previewContainer.style.display = "block";
        };
        reader.readAsDataURL(file);
    }

    // ─── Change Image ────────────────────────────────────────
    if (btnChange) {
        btnChange.addEventListener("click", () => {
            selectedFile = null;
            fileInput.value = "";
            previewContainer.style.display = "none";
            uploadZone.style.display = "block";
            resultsSection.style.display = "none";
        });
    }

    // ─── Analyze Button ──────────────────────────────────────
    if (btnAnalyze) {
        btnAnalyze.addEventListener("click", () => {
            if (!selectedFile) return;
            uploadAndPredict(selectedFile);
        });
    }

    // ─── New Scan ────────────────────────────────────────────
    if (btnNewScan) {
        btnNewScan.addEventListener("click", () => {
            selectedFile = null;
            fileInput.value = "";
            previewContainer.style.display = "none";
            uploadZone.style.display = "block";
            resultsSection.style.display = "none";
            window.scrollTo({ top: 0, behavior: "smooth" });
        });
    }

    // ─── Upload & Predict ────────────────────────────────────
    async function uploadAndPredict(file) {
        loadingOverlay.style.display = "flex";
        resultsSection.style.display = "none";

        const formData = new FormData();
        formData.append("file", file);

        try {
            const response = await fetch("/predict", {
                method: "POST",
                body: formData,
            });

            const data = await response.json();
            loadingOverlay.style.display = "none";

            if (data.error) {
                alert("Error: " + data.error);
                return;
            }

            displayResults(data);

        } catch (err) {
            loadingOverlay.style.display = "none";
            alert("Network error. Please try again.");
            console.error(err);
        }
    }

    // ─── Display Results ─────────────────────────────────────
    function displayResults(data) {
        const resultCard = document.getElementById("result-card");
        const resultIcon = document.getElementById("result-icon");
        const resultValue = document.getElementById("result-value");
        const riskBadge = document.getElementById("risk-badge");
        const confidenceValue = document.getElementById("confidence-value");
        const confidenceFill = document.getElementById("confidence-fill");
        const probNormal = document.getElementById("prob-normal");
        const probCancer = document.getElementById("prob-cancer");
        const probNormalVal = document.getElementById("prob-normal-val");
        const probCancerVal = document.getElementById("prob-cancer-val");
        const originalImage = document.getElementById("original-image");
        const gradcamImage = document.getElementById("gradcam-image");
        const resultTimestamp = document.getElementById("result-timestamp");

        // Set prediction
        resultIcon.textContent = data.risk.icon;
        resultValue.textContent = data.prediction;

        // Color the result text
        if (data.prediction === "Cancer") {
            resultValue.style.color = "#ef4444";
            resultCard.className = "glass-card result-card cancer-detected";
        } else {
            resultValue.style.color = "#10b981";
            resultCard.className = "glass-card result-card normal-detected";
        }

        // Risk badge
        riskBadge.textContent = data.risk.level;
        riskBadge.style.color = data.risk.color;
        riskBadge.style.borderColor = data.risk.color;

        // Confidence
        confidenceValue.textContent = data.confidence + "%";

        // Animate bars with delay
        setTimeout(() => {
            confidenceFill.style.width = data.confidence + "%";

            if (data.prediction === "Cancer") {
                confidenceFill.style.background = "linear-gradient(135deg, #ef4444, #f97316)";
            } else {
                confidenceFill.style.background = "linear-gradient(135deg, #10b981, #06b6d4)";
            }

            probNormal.style.width = data.probabilities.Normal + "%";
            probCancer.style.width = data.probabilities.Cancer + "%";
        }, 200);

        probNormalVal.textContent = data.probabilities.Normal + "%";
        probCancerVal.textContent = data.probabilities.Cancer + "%";

        // Images
        originalImage.src = data.image_url;
        gradcamImage.src = data.gradcam_url;

        // Timestamp
        resultTimestamp.textContent = "Analyzed at " + data.timestamp;

        // Show results
        resultsSection.style.display = "block";
        resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }
});
