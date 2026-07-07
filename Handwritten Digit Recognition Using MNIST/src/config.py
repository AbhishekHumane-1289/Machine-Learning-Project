"""
config.py
---------
Central configuration file for the Handwritten Digit Recognition project.
All paths, hyperparameters, and constants used across the project are
defined here so that every module stays in sync.
"""

import os

# ---------------------------------------------------------------------------
# BASE DIRECTORIES
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
SAMPLE_IMAGES_DIR = os.path.join(DATA_DIR, "sample_images")

MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
GRAPHS_DIR = os.path.join(OUTPUTS_DIR, "graphs")
CONFUSION_MATRIX_DIR = os.path.join(OUTPUTS_DIR, "confusion_matrix")
PREDICTIONS_DIR = os.path.join(OUTPUTS_DIR, "predictions")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")

LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Ensure all required directories exist at import time.
for directory in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLE_IMAGES_DIR,
    MODELS_DIR,
    GRAPHS_DIR,
    CONFUSION_MATRIX_DIR,
    PREDICTIONS_DIR,
    REPORTS_DIR,
    LOGS_DIR,
):
    os.makedirs(directory, exist_ok=True)

# ---------------------------------------------------------------------------
# LOCAL MNIST FILE (offline mode)
# ---------------------------------------------------------------------------
# If a mnist.npz file is placed here, data_loader.py will load it directly
# instead of trying to download from the internet.
LOCAL_MNIST_PATH = os.path.join(RAW_DATA_DIR, "mnist.npz")

# ---------------------------------------------------------------------------
# OUT-OF-DISTRIBUTION / "IS THIS ACTUALLY A DIGIT" DETECTION
# ---------------------------------------------------------------------------
# A softmax classifier always outputs a probability distribution over its
# 10 classes, even for input that isn't a digit at all (a cat photo, a
# random image, noise). These thresholds gate the input through classical
# image-statistics checks BEFORE it ever reaches the model, so non-digit
# images get rejected with a clear message instead of a confident-looking
# wrong answer. Values were empirically measured against real handwritten
# digits vs. real photographs and random noise.
MAX_EDGE_DENSITY_CROP = 0.12     # edge density *within the digit's bounding box*; digits ~0.05-0.09, photos 0.16+
MIN_FOREGROUND_RATIO = 0.005     # rejects essentially-blank images
MAX_FOREGROUND_RATIO = 0.40      # rejects busy/cluttered whole images
MAX_CONNECTED_COMPONENTS = 6     # rejects highly fragmented/textured images (catches noise: 30-50+ components)
LOW_CONFIDENCE_WARNING_THRESHOLD = 0.40  # below this, still predict but flag as low-confidence

# ---------------------------------------------------------------------------
# DATASET / IMAGE CONFIG
# ---------------------------------------------------------------------------
IMAGE_SIZE = 28            # MNIST images are 28x28
NUM_CHANNELS = 1           # Grayscale
NUM_CLASSES = 10           # Digits 0-9

# ---------------------------------------------------------------------------
# MODEL ARCHITECTURE
# ---------------------------------------------------------------------------
# "cnn" (default) is far more robust to shifted/rotated/differently-centered
# real-world input and clearly separates visually similar digit pairs
# (4/9, 1/7, 3/8, 5/6). "dense" keeps the original fully-connected network
# available for comparison.
MODEL_ARCHITECTURE = "cnn"

# ---------------------------------------------------------------------------
# TRAINING HYPERPARAMETERS
# ---------------------------------------------------------------------------
BATCH_SIZE = 128
EPOCHS = 25
LEARNING_RATE = 0.001
OPTIMIZER = "adam"
VALIDATION_SPLIT = 0.1
RANDOM_SEED = 42

EARLY_STOPPING_PATIENCE = 5

# ---------------------------------------------------------------------------
# MODEL PATHS
# ---------------------------------------------------------------------------
MODEL_NAME = "mnist_digit_classifier.keras"
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, MODEL_NAME)
BEST_MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "best_" + MODEL_NAME)
HISTORY_SAVE_PATH = os.path.join(MODELS_DIR, "training_history.json")

# ---------------------------------------------------------------------------
# OUTPUT / GRAPH PATHS
# ---------------------------------------------------------------------------
ACCURACY_GRAPH_PATH = os.path.join(GRAPHS_DIR, "accuracy_graph.png")
LOSS_GRAPH_PATH = os.path.join(GRAPHS_DIR, "loss_graph.png")
CONFUSION_MATRIX_PATH = os.path.join(CONFUSION_MATRIX_DIR, "confusion_matrix.png")
SAMPLE_PREDICTIONS_PATH = os.path.join(GRAPHS_DIR, "sample_predictions.png")
WRONG_PREDICTIONS_PATH = os.path.join(GRAPHS_DIR, "wrong_predictions.png")
METRICS_REPORT_PATH = os.path.join(REPORTS_DIR, "metrics_report.json")
CLASSIFICATION_REPORT_PATH = os.path.join(REPORTS_DIR, "classification_report.txt")

# ---------------------------------------------------------------------------
# FLASK APP CONFIG
# ---------------------------------------------------------------------------
UPLOAD_FOLDER = os.path.join(BASE_DIR, "app", "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}
MAX_CONTENT_LENGTH_MB = 8

SECRET_KEY = "change-this-secret-key-in-production"
