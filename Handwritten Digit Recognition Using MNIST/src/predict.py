"""
predict.py
----------
Loads the trained model and runs predictions on custom
(user-uploaded) handwritten digit images.
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from src import config
from src.preprocessing import NotADigitError, preprocess_uploaded_image
from src.utils import get_logger

logger = get_logger(__name__)

_model_cache = None


def get_model():
    """
    Load the trained Keras model, caching it in memory so repeated
    predictions (e.g. in the Flask app) don't reload from disk each time.
    """
    global _model_cache
    if _model_cache is None:
        logger.info(f"Loading model from {config.MODEL_SAVE_PATH}")
        _model_cache = load_model(config.MODEL_SAVE_PATH)
    return _model_cache


def predict_digit(image: np.ndarray, model=None) -> dict:
    """
    Predict the digit present in a raw uploaded image (as a numpy array
    loaded via cv2.imread or similar).

    Args:
        image: Raw BGR/RGB/grayscale image array.
        model: Optional pre-loaded Keras model; loads default if None.

    Returns:
        dict with keys:
            predicted_digit (int)
            confidence (float, 0-100)
            probabilities (dict[str, float]) - probability per class
            low_confidence (bool) - True if confidence is below the
                configured warning threshold, suggesting the image may
                not be a clear digit even though it passed the initial
                out-of-distribution check.

    Raises:
        NotADigitError: if the image doesn't plausibly contain a
            handwritten digit (e.g. it's a photo, noise, or blank).
            Callers (like the Flask app) should catch this and show a
            friendly message rather than a wrong prediction.
    """
    if model is None:
        model = get_model()

    # Raises NotADigitError if the image fails out-of-distribution checks.
    tensor = preprocess_uploaded_image(image)

    probabilities = model.predict(tensor, verbose=0)[0]

    predicted_digit = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities) * 100)

    probability_dict = {
        str(digit): round(float(prob) * 100, 2)
        for digit, prob in enumerate(probabilities)
    }

    result = {
        "predicted_digit": predicted_digit,
        "confidence": round(confidence, 2),
        "probabilities": probability_dict,
        "low_confidence": (confidence / 100.0) < config.LOW_CONFIDENCE_WARNING_THRESHOLD,
    }

    logger.info(f"Prediction result: {result}")
    return result


def predict_from_path(image_path: str, model=None) -> dict:
    """Convenience wrapper: load an image from disk, then predict."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image at path: {image_path}")
    return predict_digit(image, model=model)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.predict <path_to_image>")
        sys.exit(1)

    try:
        output = predict_from_path(sys.argv[1])
        print(output)
    except NotADigitError as exc:
        print(f"Not a digit: {exc}")
