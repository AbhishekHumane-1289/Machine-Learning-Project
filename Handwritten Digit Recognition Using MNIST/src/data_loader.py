"""
data_loader.py
--------------
Handles loading the MNIST dataset. Checks for a local mnist.npz file
first (see config.LOCAL_MNIST_PATH) so the project can run fully
offline; falls back to Keras' built-in downloader otherwise.
"""

import os

import numpy as np

from src import config
from src.utils import get_logger, timeit

logger = get_logger(__name__)


@timeit
def load_mnist_data():
    """
    Load the MNIST dataset, preferring a local file over the network.

    Resolution order:
        1. config.LOCAL_MNIST_PATH (data/raw/mnist.npz), if it exists.
        2. Keras' built-in downloader (tensorflow.keras.datasets.mnist),
           which downloads and caches the dataset automatically.

    Returns:
        tuple: (x_train, y_train, x_test, y_test) as numpy arrays.
    """
    if os.path.exists(config.LOCAL_MNIST_PATH):
        x_train, y_train, x_test, y_test = _load_from_local_file(config.LOCAL_MNIST_PATH)
    else:
        x_train, y_train, x_test, y_test = _load_from_keras()

    print_dataset_info(x_train, y_train, x_test, y_test)
    return x_train, y_train, x_test, y_test


def _load_from_local_file(filepath: str):
    """Load MNIST arrays directly from a local .npz file (offline mode)."""
    logger.info(f"Found local MNIST file at {filepath} — loading offline.")
    with np.load(filepath, allow_pickle=True) as f:
        x_train = f["x_train"]
        y_train = f["y_train"]
        x_test = f["x_test"]
        y_test = f["y_test"]
    return x_train, y_train, x_test, y_test


def _load_from_keras():
    """Load MNIST via Keras' built-in downloader (requires internet access)."""
    from tensorflow.keras.datasets import mnist

    logger.info("No local MNIST file found. Downloading via Keras (requires internet)...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    return x_train, y_train, x_test, y_test


def print_dataset_info(x_train, y_train, x_test, y_test) -> None:
    """Print a summary of the loaded dataset's shape and class balance."""
    logger.info("=" * 60)
    logger.info("MNIST DATASET SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Training samples : {x_train.shape[0]}")
    logger.info(f"Test samples     : {x_test.shape[0]}")
    logger.info(f"Image shape      : {x_train.shape[1:]}")
    logger.info(f"Pixel value range: [{x_train.min()}, {x_train.max()}]")

    unique, counts = np.unique(y_train, return_counts=True)
    class_distribution = dict(zip(unique.tolist(), counts.tolist()))
    logger.info(f"Training class distribution: {class_distribution}")
    logger.info("=" * 60)


if __name__ == "__main__":
    load_mnist_data()
