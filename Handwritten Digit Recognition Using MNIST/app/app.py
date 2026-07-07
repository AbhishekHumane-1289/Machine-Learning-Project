"""
app.py
------
Flask web application for the Handwritten Digit Recognition project.

Routes:
    /            - Home page
    /about       - About page
    /predict     - Upload page (GET) + prediction handler (POST)
    /predict-canvas (POST) - Predict a digit drawn on the HTML canvas
    /history     - View prediction history (CSV-backed)
    /api/device-info - JSON endpoint with CPU/GPU info
"""

import csv
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

# Make the project root importable so `src.*` modules resolve correctly
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src import config  # noqa: E402
from src.predict import get_model, predict_digit  # noqa: E402
from src.preprocessing import NotADigitError  # noqa: E402
from src.utils import allowed_file, get_device_info, get_logger  # noqa: E402

logger = get_logger(__name__)

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY
app.config["UPLOAD_FOLDER"] = config.UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH_MB * 1024 * 1024

HISTORY_CSV = os.path.join(config.PREDICTIONS_DIR, "prediction_history.csv")


def ensure_history_file():
    """Create the prediction-history CSV with a header row if missing."""
    if not os.path.exists(HISTORY_CSV):
        with open(HISTORY_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "filename", "predicted_digit", "confidence"])


def log_prediction_to_history(filename: str, digit: int, confidence: float):
    """Append a single prediction record to the CSV history file."""
    ensure_history_file()
    with open(HISTORY_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().isoformat(timespec="seconds"), filename, digit, confidence])


def try_load_model():
    """Attempt to load the model at startup; log a warning if unavailable."""
    try:
        get_model()
        logger.info("Model loaded successfully at startup.")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Model not available yet: {exc}")
        return False


MODEL_READY = try_load_model()


@app.route("/")
def home():
    """Render the home page."""
    return render_template("index.html", model_ready=MODEL_READY)


@app.route("/about")
def about():
    """Render the about page."""
    return render_template("about.html")


@app.route("/device-info")
def device_info():
    """Return CPU/GPU + TensorFlow info as JSON."""
    try:
        info = get_device_info()
    except Exception as exc:  # noqa: BLE001
        info = {"error": str(exc)}
    return jsonify(info)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """
    GET: show the upload form.
    POST: handle the uploaded image, run prediction, and render results.
    """
    if request.method == "GET":
        return render_template("index.html", model_ready=MODEL_READY, show_upload=True)

    if not MODEL_READY:
        return render_template(
            "result.html",
            error="Model is not trained/available yet. Please run training first.",
        )

    if "file" not in request.files:
        return render_template("result.html", error="No file part in the request.")

    file = request.files["file"]

    if file.filename == "":
        return render_template("result.html", error="No file selected.")

    if not allowed_file(file.filename):
        return render_template(
            "result.html",
            error="Unsupported file type. Please upload a PNG, JPG, JPEG, or BMP image.",
        )

    filename = secure_filename(f"{int(time.time())}_{file.filename}")
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        image = cv2.imread(filepath)
        if image is None:
            raise ValueError("Uploaded file could not be read as an image.")

        result = predict_digit(image)
        log_prediction_to_history(filename, result["predicted_digit"], result["confidence"])

        return render_template(
            "result.html",
            digit=result["predicted_digit"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            low_confidence=result["low_confidence"],
            image_path=url_for("static", filename=f"uploads/{filename}"),
        )
    except NotADigitError as exc:
        logger.info(f"Rejected non-digit upload: {exc}")
        return render_template(
            "result.html",
            error="This doesn't look like a handwritten digit. Please upload a clear "
            "photo of a single digit (0-9) — ideally dark strokes on a plain, "
            "light background, with nothing else in the frame.",
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed")
        return render_template("result.html", error=f"Prediction failed: {exc}")


@app.route("/predict-canvas", methods=["POST"])
def predict_canvas():
    """
    Accept a base64-encoded PNG (from the HTML drawing canvas) as JSON
    and return a JSON prediction result.
    """
    if not MODEL_READY:
        return jsonify({"error": "Model not available."}), 503

    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"error": "No image data provided."}), 400

    try:
        import base64

        header, encoded = data["image"].split(",", 1)
        decoded = base64.b64decode(encoded)
        np_arr = np.frombuffer(decoded, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({"error": "Could not decode image."}), 400

        result = predict_digit(image)

        filename = f"canvas_{int(time.time())}.png"
        log_prediction_to_history(filename, result["predicted_digit"], result["confidence"])

        return jsonify(result)
    except NotADigitError as exc:
        logger.info(f"Rejected non-digit canvas input: {exc}")
        return jsonify({
            "error": "That doesn't look like a digit. Try drawing a single, "
            "bold digit (0-9) that fills most of the canvas."
        }), 422
    except Exception as exc:  # noqa: BLE001
        logger.exception("Canvas prediction failed")
        return jsonify({"error": str(exc)}), 500


@app.route("/history")
def history():
    """Display the CSV-backed prediction history as an HTML table."""
    ensure_history_file()
    records = []
    with open(HISTORY_CSV, "r", newline="") as f:
        reader = csv.DictReader(f)
        records = list(reader)
    return render_template("about.html", history_records=records)


@app.errorhandler(404)
def page_not_found(_error):
    """Custom 404 page."""
    return render_template("404.html"), 404


@app.errorhandler(413)
def file_too_large(_error):
    """Handle files exceeding MAX_CONTENT_LENGTH."""
    return render_template("result.html", error="File too large. Max size is 8MB."), 413


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
