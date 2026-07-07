"""
utils.py
--------
Shared helper/utility functions used across the project: logging setup,
timing decorators, JSON I/O, and small reusable helpers.
"""

import json
import logging
import os
import time
from functools import wraps

from src import config


def get_logger(name: str) -> logging.Logger:
    """
    Create (or fetch) a configured logger that writes to both console
    and a rotating log file under LOGS_DIR.

    Args:
        name: Name of the logger (usually __name__).

    Returns:
        A configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Logger already configured; avoid adding duplicate handlers.
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    log_file = os.path.join(config.LOGS_DIR, "project.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def timeit(func):
    """Decorator that logs the execution time of the wrapped function."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start_time
        logger.info(f"'{func.__name__}' completed in {elapsed:.2f} seconds.")
        return result

    return wrapper


def save_json(data: dict, filepath: str) -> None:
    """Save a dictionary as a JSON file, creating parent dirs if needed."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)


def load_json(filepath: str) -> dict:
    """Load a JSON file into a dictionary."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"JSON file not found: {filepath}")
    with open(filepath, "r") as f:
        return json.load(f)


def allowed_file(filename: str) -> bool:
    """Check whether an uploaded file has an allowed image extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_EXTENSIONS
    )


def get_device_info() -> dict:
    """
    Return information about available compute devices (CPU/GPU).
    Useful for displaying hardware info in the web app and logs.
    """
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    cpus = tf.config.list_physical_devices("CPU")

    return {
        "tensorflow_version": tf.__version__,
        "gpu_available": len(gpus) > 0,
        "num_gpus": len(gpus),
        "gpu_devices": [gpu.name for gpu in gpus],
        "num_cpus": len(cpus),
    }


def format_bytes(num_bytes: int) -> str:
    """Convert a byte count into a human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024.0:
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.2f} TB"
