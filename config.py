"""
Configuration for Pancreatic Cancer Detection System
"""
import os

# ─── Paths ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
GRADCAM_DIR = os.path.join(BASE_DIR, "static", "gradcam")

MODEL_PATH = os.path.join(MODEL_DIR, "pancreatic_cancer_model.pth")

# ─── Model Settings ──────────────────────────────────────────
IMAGE_SIZE = 224
NUM_CLASSES = 2
CLASS_NAMES = ["Cancer", "Normal"]  # Alphabetical index from PyTorch ImageFolder
CONFIDENCE_THRESHOLD = 0.5

# ─── Training Hyperparameters ────────────────────────────────
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
NUM_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 5
TRAIN_SPLIT = 0.8

# ─── Flask Settings ──────────────────────────────────────────
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = True
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max upload
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff", "dcm"}

# ─── Create directories ──────────────────────────────────────
for d in [DATA_DIR, MODEL_DIR, UPLOAD_DIR, GRADCAM_DIR]:
    os.makedirs(d, exist_ok=True)
