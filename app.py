"""
Flask Application for Pancreatic Cancer Detection
- Image upload and prediction
- Grad-CAM visualization
- Premium glassmorphism UI
"""
import os
import uuid
import time
from flask import Flask, render_template, request, jsonify, session
import torch
from PIL import Image
import config
from model import PancreaticCancerModel, GradCAM, get_transform, predict, load_model

app = Flask(__name__)
app.secret_key = "pancreatic-cancer-detection-2024"
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

# ─── Globals ──────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
grad_cam = None


def get_model():
    """Lazy-load the model."""
    global model, grad_cam
    if model is None:
        if os.path.exists(config.MODEL_PATH):
            model = load_model(config.MODEL_PATH, device)
            grad_cam = GradCAM(model)
            print(f"✅ Model loaded from {config.MODEL_PATH}")
        else:
            print("⚠️  No trained model found. Using untrained model for demo.")
            model = PancreaticCancerModel().to(device)
            model.eval()
            grad_cam = GradCAM(model)
    return model, grad_cam


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_EXTENSIONS


def get_risk_level(confidence, class_name):
    """Categorize risk level based on prediction."""
    if class_name == "Normal":
        if confidence > 0.9:
            return {"level": "Low Risk", "color": "#10b981", "icon": "✅"}
        elif confidence > 0.7:
            return {"level": "Low-Moderate", "color": "#84cc16", "icon": "🟢"}
        else:
            return {"level": "Uncertain", "color": "#f59e0b", "icon": "⚠️"}
    else:  # Cancer
        if confidence > 0.9:
            return {"level": "High Risk", "color": "#ef4444", "icon": "🔴"}
        elif confidence > 0.7:
            return {"level": "Moderate-High", "color": "#f97316", "icon": "🟠"}
        else:
            return {"level": "Moderate", "color": "#f59e0b", "icon": "⚠️"}


# ─── Routes ───────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    """Handle image upload and return prediction."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Allowed: PNG, JPG, JPEG, BMP, TIFF"}), 400

    try:
        # Save uploaded file
        file_id = str(uuid.uuid4())[:8]
        ext = file.filename.rsplit(".", 1)[1].lower()
        filename = f"{file_id}.{ext}"
        upload_path = os.path.join(config.UPLOAD_DIR, filename)
        os.makedirs(config.UPLOAD_DIR, exist_ok=True)
        file.save(upload_path)

        # Run prediction
        mdl, gcam = get_model()
        result = predict(mdl, upload_path, device)

        # Generate Grad-CAM
        gradcam_filename = f"gradcam_{file_id}.png"
        gradcam_path = os.path.join(config.GRADCAM_DIR, gradcam_filename)
        os.makedirs(config.GRADCAM_DIR, exist_ok=True)

        transform = get_transform(training=False)
        img = Image.open(upload_path).convert("RGB")
        input_tensor = transform(img).unsqueeze(0).to(device)

        heatmap = gcam.generate(input_tensor, target_class=result["class_idx"])
        gcam.overlay(upload_path, heatmap, gradcam_path)

        # Risk assessment
        risk = get_risk_level(result["confidence"], result["class_name"])

        # Build response
        response = {
            "success": True,
            "prediction": result["class_name"],
            "confidence": round(result["confidence"] * 100, 2),
            "probabilities": {
                k: round(v * 100, 2) for k, v in result["probabilities"].items()
            },
            "risk": risk,
            "image_url": f"/static/uploads/{filename}",
            "gradcam_url": f"/static/gradcam/{gradcam_filename}",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        # Save to session history
        if "history" not in session:
            session["history"] = []
        session["history"].insert(0, {
            "prediction": result["class_name"],
            "confidence": round(result["confidence"] * 100, 2),
            "risk_level": risk["level"],
            "timestamp": response["timestamp"],
        })
        session["history"] = session["history"][:20]  # Keep last 20
        session.modified = True

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/history")
def history():
    """Return prediction history."""
    return jsonify(session.get("history", []))


# ─── Main ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🔬 Pancreatic Cancer Detection System")
    print("=" * 60)
    get_model()  # Pre-load model
    print(f"🌐 Starting server at http://localhost:{config.FLASK_PORT}")
    print("=" * 60 + "\n")
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
    )
