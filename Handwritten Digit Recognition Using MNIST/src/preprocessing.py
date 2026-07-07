"""
preprocessing.py
----------------
All data preprocessing logic:
  * Normalization, reshaping, one-hot encoding for training data.
  * Full image-cleanup pipeline for arbitrary user-uploaded photos of
    handwritten digits (grayscale conversion, thresholding, noise
    removal, inversion, centering, padding, resizing).
"""

import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical

from src import config
from src.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# TRAINING-DATA PREPROCESSING
# ---------------------------------------------------------------------------
def preprocess_training_data(x_train, y_train, x_test, y_test):
    """
    Normalize, reshape, and one-hot encode the MNIST train/test data.

    Returns:
        tuple: (x_train, y_train, x_test, y_test) ready for model.fit().
    """
    logger.info("Preprocessing training/test data...")

    x_train = normalize_images(x_train)
    x_test = normalize_images(x_test)

    x_train = reshape_images(x_train)
    x_test = reshape_images(x_test)

    y_train = to_categorical(y_train, config.NUM_CLASSES)
    y_test = to_categorical(y_test, config.NUM_CLASSES)

    logger.info(f"x_train shape: {x_train.shape}, y_train shape: {y_train.shape}")
    logger.info(f"x_test shape : {x_test.shape}, y_test shape : {y_test.shape}")

    return x_train, y_train, x_test, y_test


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Scale pixel values from [0, 255] to [0, 1]."""
    return images.astype("float32") / 255.0


def reshape_images(images: np.ndarray) -> np.ndarray:
    """Reshape flat/2D images into (N, 28, 28, 1) for the network input."""
    return images.reshape(
        -1, config.IMAGE_SIZE, config.IMAGE_SIZE, config.NUM_CHANNELS
    )


# ---------------------------------------------------------------------------
# CUSTOM UPLOADED IMAGE PREPROCESSING
# ---------------------------------------------------------------------------
def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/RGB image to single-channel grayscale."""
    if len(image.shape) == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def remove_noise(image: np.ndarray) -> np.ndarray:
    """Apply a slight Gaussian blur + median blur to remove speckle noise."""
    image = cv2.GaussianBlur(image, (5, 5), 0)
    image = cv2.medianBlur(image, 3)
    return image


def apply_threshold(image: np.ndarray) -> np.ndarray:
    """
    Binarize the image using Otsu's thresholding so the digit stands out
    clearly from the background.
    """
    _, thresholded = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return thresholded


def maybe_invert_colors(image: np.ndarray) -> np.ndarray:
    """
    MNIST digits are white-on-black. If the uploaded image is
    black-on-white (more background pixels are bright), invert it.
    """
    if np.mean(image) > 127:
        image = cv2.bitwise_not(image)
    return image


def crop_to_bounding_box(image: np.ndarray) -> np.ndarray:
    """
    Find the bounding box of the digit's pixels and crop tightly around
    it, so the digit is isolated before size-normalization/centering.
    """
    coords = cv2.findNonZero(image)
    if coords is None:
        return image
    x, y, w, h = cv2.boundingRect(coords)
    return image[y : y + h, x : x + w]


def _get_best_shift(image: np.ndarray) -> tuple:
    """
    Compute the (x, y) pixel shift needed to move the image's center of
    mass to the center of the frame. This mirrors the normalization
    procedure originally used to construct the MNIST dataset itself.
    """
    moments = cv2.moments(image)
    if moments["m00"] == 0:
        return 0, 0

    center_x = moments["m10"] / moments["m00"]
    center_y = moments["m01"] / moments["m00"]

    rows, cols = image.shape
    shift_x = int(round(cols / 2.0 - center_x))
    shift_y = int(round(rows / 2.0 - center_y))
    return shift_x, shift_y


def _shift_image(image: np.ndarray, shift_x: int, shift_y: int) -> np.ndarray:
    """Translate an image by (shift_x, shift_y) pixels."""
    rows, cols = image.shape
    transform_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    return cv2.warpAffine(image, transform_matrix, (cols, rows))


def center_by_mass(image: np.ndarray, size: int = config.IMAGE_SIZE) -> np.ndarray:
    """
    Reproduce MNIST's own digit-normalization procedure:
      1. Resize the tightly-cropped digit so its longer side is 20px,
         preserving aspect ratio (MNIST digits occupy a 20x20 core
         inside the full 28x28 frame).
      2. Pad it into a `size`x`size` frame.
      3. Shift the frame so the digit's center of mass sits at the
         exact center of the image (not just its bounding box).

    This matters because a plain bounding-box crop centers digits
    inconsistently with how the model's training data was centered —
    a 9 whose loop sits slightly off from where the network expects it
    can easily be read as a 4 or a 7. Center-of-mass alignment removes
    that mismatch.
    """
    if image.size == 0 or np.count_nonzero(image) == 0:
        return np.zeros((size, size), dtype=image.dtype)

    rows, cols = image.shape

    if rows > cols:
        factor = 20.0 / rows
        new_rows = 20
        new_cols = max(1, int(round(cols * factor)))
    else:
        factor = 20.0 / cols
        new_cols = 20
        new_rows = max(1, int(round(rows * factor)))

    resized = cv2.resize(image, (new_cols, new_rows), interpolation=cv2.INTER_AREA)

    pad_rows = size - new_rows
    pad_cols = size - new_cols
    top = pad_rows // 2
    bottom = pad_rows - top
    left = pad_cols // 2
    right = pad_cols - left

    framed = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0
    )

    shift_x, shift_y = _get_best_shift(framed)
    centered = _shift_image(framed, shift_x, shift_y)

    return centered


def resize_image(image: np.ndarray, size: int = config.IMAGE_SIZE) -> np.ndarray:
    """Resize the image to the target size expected by the model (28x28)."""
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def assess_digit_likelihood(gray_image: np.ndarray, thresholded_image: np.ndarray) -> dict:
    """
    Run classical image-statistics checks to estimate whether an image
    plausibly contains a single handwritten digit, BEFORE it's ever
    passed to the neural network. This exists because a softmax
    classifier has no concept of "not a digit" — it will always output
    a confident-looking probability distribution over 0-9 for any
    input, including photos, noise, or blank images.

    Checks used (all measured empirically against real digits vs. real
    photographs and noise):
      * Edge density *within the digit's own bounding box* (Canny) —
        by far the strongest signal. Clean pen strokes have very few
        internal edges relative to their crop area (~0.05-0.09); real
        photos are much busier even when cropped tight (~0.16+), and
        noise is busier still (~0.35+). Measuring this on the whole
        image is unreliable (blurred photo backgrounds dilute it), so
        it's measured on the same crop the model will actually see.
      * Whole-image foreground pixel ratio — near-zero means blank;
        very high means a busy/cluttered image rather than a simple
        stroke.
      * Connected component count — noisy/textured images fragment
        into many small contours after thresholding; a single digit
        does not.

    Args:
        gray_image: Grayscale version of the input (before thresholding).
        thresholded_image: Binarized (0/255) version of the input.

    Returns:
        dict with keys: is_digit (bool), reasons (list[str] of failed
        checks), and the raw statistics for logging/debugging.
    """
    total_pixels = thresholded_image.size
    foreground_pixels = np.count_nonzero(thresholded_image)
    foreground_ratio = foreground_pixels / total_pixels if total_pixels else 0.0

    contours, _ = cv2.findContours(
        thresholded_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    significant_contours = [c for c in contours if cv2.contourArea(c) > 15]
    num_components = len(significant_contours)

    edge_density_crop = 0.0
    if significant_contours:
        largest = max(significant_contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        gray_crop = gray_image[y : y + h, x : x + w]
        if gray_crop.size > 0:
            edges = cv2.Canny(gray_crop, 50, 150)
            edge_density_crop = np.count_nonzero(edges) / edges.size if edges.size else 0.0

    stats = {
        "foreground_ratio": round(float(foreground_ratio), 4),
        "num_components": num_components,
        "edge_density_crop": round(float(edge_density_crop), 4),
    }

    reasons = []

    if foreground_ratio < config.MIN_FOREGROUND_RATIO:
        reasons.append("Image appears blank — no clear digit was found.")
    if foreground_ratio > config.MAX_FOREGROUND_RATIO:
        reasons.append("Image looks too busy/cluttered to be a single digit.")
    if num_components > config.MAX_CONNECTED_COMPONENTS:
        reasons.append("Image contains too many disconnected shapes for a single digit.")
    if edge_density_crop > config.MAX_EDGE_DENSITY_CROP:
        reasons.append("Image has too much visual detail/texture to be a simple handwritten digit.")

    is_digit = len(reasons) == 0

    logger.info(f"Digit-likelihood assessment: is_digit={is_digit}, stats={stats}")

    return {"is_digit": is_digit, "reasons": reasons, "stats": stats}


class NotADigitError(ValueError):
    """Raised when the input image doesn't plausibly contain a handwritten digit."""

    def __init__(self, reasons: list, stats: dict):
        self.reasons = reasons
        self.stats = stats
        message = " ".join(reasons) if reasons else "This doesn't look like a handwritten digit."
        super().__init__(message)


def preprocess_uploaded_image(image: np.ndarray, skip_ood_check: bool = False) -> np.ndarray:
    """
    Full pipeline that turns an arbitrary uploaded photo of a handwritten
    digit into a normalized (1, 28, 28, 1) tensor ready for prediction.

    Steps: grayscale -> denoise -> invert (if needed) -> threshold ->
    out-of-distribution check -> crop to bounding box -> center by mass
    (MNIST-style normalization) -> normalize -> reshape.

    Args:
        image: Raw BGR/RGB/grayscale image array.
        skip_ood_check: If True, bypasses the "is this actually a digit"
            gate. Used internally for tests/debugging only.

    Raises:
        NotADigitError: if the image fails the digit-likelihood checks.
    """
    logger.info("Preprocessing uploaded image for prediction...")

    gray = convert_to_grayscale(image)
    denoised = remove_noise(gray)
    inverted = maybe_invert_colors(denoised)
    thresholded = apply_threshold(inverted)

    if not skip_ood_check:
        assessment = assess_digit_likelihood(gray, thresholded)
        if not assessment["is_digit"]:
            raise NotADigitError(assessment["reasons"], assessment["stats"])

    cropped = crop_to_bounding_box(thresholded)

    if cropped.size == 0:
        cropped = thresholded

    centered = center_by_mass(cropped)

    normalized = normalize_images(centered)
    tensor = normalized.reshape(1, config.IMAGE_SIZE, config.IMAGE_SIZE, 1)

    return tensor

