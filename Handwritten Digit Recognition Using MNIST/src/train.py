"""
train.py
--------
Orchestrates model training: loading data, preprocessing, building the
model, training with callbacks, and persisting the trained model and
training history to disk.
"""

import json
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src import config
from src.data_loader import load_mnist_data
from src.model import build_model
from src.preprocessing import preprocess_training_data
from src.utils import get_logger, save_json, timeit

logger = get_logger(__name__)


def set_random_seeds(seed: int = config.RANDOM_SEED) -> None:
    """Fix random seeds across numpy/tensorflow for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_callbacks():
    """Build the EarlyStopping + ModelCheckpoint callbacks used in training."""
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    checkpoint = ModelCheckpoint(
        filepath=config.BEST_MODEL_SAVE_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )

    return [early_stopping, checkpoint]


@timeit
def train_model():
    """
    Full training pipeline:
      1. Set seeds
      2. Load + preprocess MNIST data
      3. Build model
      4. Train with EarlyStopping/ModelCheckpoint
      5. Save final model + training history

    Returns:
        tuple: (trained_model, history_dict, (x_test, y_test))
    """
    set_random_seeds()

    x_train, y_train, x_test, y_test = load_mnist_data()
    x_train, y_train, x_test, y_test = preprocess_training_data(
        x_train, y_train, x_test, y_test
    )

    model = build_model()
    callbacks = get_callbacks()

    logger.info("Starting training...")
    start_time = time.time()

    history = model.fit(
        x_train,
        y_train,
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_split=config.VALIDATION_SPLIT,
        callbacks=callbacks,
        verbose=1,
    )

    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time:.2f} seconds.")

    model.save(config.MODEL_SAVE_PATH)
    logger.info(f"Final model saved to {config.MODEL_SAVE_PATH}")

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    history_dict["training_time_seconds"] = training_time
    save_json(history_dict, config.HISTORY_SAVE_PATH)
    logger.info(f"Training history saved to {config.HISTORY_SAVE_PATH}")

    return model, history_dict, (x_test, y_test)


if __name__ == "__main__":
    train_model()
