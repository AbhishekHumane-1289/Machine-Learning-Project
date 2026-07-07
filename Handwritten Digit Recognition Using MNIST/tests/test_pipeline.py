"""
test_pipeline.py
-----------------
Basic unit tests covering config integrity, preprocessing correctness,
and model architecture — fast enough to run without a GPU or full
training cycle.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.model import build_model
from src.preprocessing import (
    NotADigitError,
    normalize_images,
    preprocess_uploaded_image,
    reshape_images,
)


def test_config_paths_exist():
    """All directories referenced in config.py should exist on disk."""
    assert os.path.isdir(config.MODELS_DIR)
    assert os.path.isdir(config.GRAPHS_DIR)
    assert os.path.isdir(config.OUTPUTS_DIR)


def test_normalize_images_range():
    """Normalized images should fall strictly within [0, 1]."""
    dummy = np.random.randint(0, 256, size=(4, 28, 28), dtype=np.uint8)
    normalized = normalize_images(dummy)
    assert normalized.max() <= 1.0
    assert normalized.min() >= 0.0


def test_reshape_images_shape():
    """Reshaping should produce (N, 28, 28, 1) tensors."""
    dummy = np.random.rand(5, 28, 28).astype("float32")
    reshaped = reshape_images(dummy)
    assert reshaped.shape == (5, 28, 28, 1)


def test_preprocess_uploaded_image_output_shape():
    """The full uploaded-image pipeline must output a (1, 28, 28, 1) tensor."""
    dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
    dummy_image[30:70, 30:70] = 255  # simulate a white blob (the "digit")
    tensor = preprocess_uploaded_image(dummy_image)
    assert tensor.shape == (1, config.IMAGE_SIZE, config.IMAGE_SIZE, 1)
    assert tensor.max() <= 1.0
    assert tensor.min() >= 0.0


def test_rejects_random_noise_image():
    """A random-noise image should be rejected as not a digit."""
    rng = np.random.default_rng(0)
    noise_image = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    with pytest.raises(NotADigitError):
        preprocess_uploaded_image(noise_image)


def test_rejects_blank_image():
    """A blank white image should be rejected as not a digit."""
    blank_image = np.full((200, 200, 3), 255, dtype=np.uint8)
    with pytest.raises(NotADigitError):
        preprocess_uploaded_image(blank_image)


def test_accepts_clean_digit_like_shape():
    """A clean, digit-like stroke pattern should pass the OOD gate."""
    import cv2

    dummy_image = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.putText(dummy_image, "5", (15, 95), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 10)
    tensor = preprocess_uploaded_image(dummy_image)
    assert tensor.shape == (1, config.IMAGE_SIZE, config.IMAGE_SIZE, 1)


def test_build_model_output_shape():
    """The model should output a 10-class softmax distribution."""
    model = build_model()
    dummy_input = np.random.rand(2, 28, 28, 1).astype("float32")
    output = model.predict(dummy_input, verbose=0)
    assert output.shape == (2, config.NUM_CLASSES)
    # Softmax outputs should sum to ~1 per sample
    sums = output.sum(axis=1)
    np.testing.assert_allclose(sums, np.ones_like(sums), atol=1e-4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
