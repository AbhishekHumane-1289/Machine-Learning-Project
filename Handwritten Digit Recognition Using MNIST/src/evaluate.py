"""
evaluate.py
-----------
Evaluates a trained model on the MNIST test set: computes accuracy,
precision, recall, F1, classification report, confusion matrix, and
generates all diagnostic visualizations (accuracy/loss curves,
confusion matrix heatmap, correct/incorrect prediction samples).
"""

import json
import os

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for servers/CI
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras.models import load_model

from src import config
from src.data_loader import load_mnist_data
from src.preprocessing import preprocess_training_data
from src.utils import get_logger, load_json, save_json, timeit

logger = get_logger(__name__)


@timeit
def evaluate_model(model=None, test_data=None):
    """
    Evaluate a trained model, save all metrics/reports, and generate the
    full suite of diagnostic plots.

    Args:
        model: A loaded/trained Keras model. If None, loads from disk.
        test_data: Optional (x_test, y_test) tuple already preprocessed.
                   If None, loads and preprocesses MNIST test data.

    Returns:
        dict: Summary of computed metrics.
    """
    if model is None:
        model = load_model(config.MODEL_SAVE_PATH)
        logger.info(f"Loaded model from {config.MODEL_SAVE_PATH}")

    if test_data is None:
        x_train, y_train, x_test, y_test = load_mnist_data()
        _, _, x_test, y_test = preprocess_training_data(x_train, y_train, x_test, y_test)
    else:
        x_test, y_test = test_data

    logger.info("Evaluating model on test set...")
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    precision = precision_score(y_true, y_pred, average="macro")
    recall = recall_score(y_true, y_pred, average="macro")
    f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, digits=4)
    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }

    logger.info(f"Metrics: {metrics}")

    save_json(metrics, config.METRICS_REPORT_PATH)
    with open(config.CLASSIFICATION_REPORT_PATH, "w") as f:
        f.write(report)

    plot_confusion_matrix(cm)
    plot_sample_predictions(x_test, y_true, y_pred)
    plot_wrong_predictions(x_test, y_true, y_pred)

    if os.path.exists(config.HISTORY_SAVE_PATH):
        try:
            history = load_json(config.HISTORY_SAVE_PATH)
            plot_accuracy_curve(history)
            plot_loss_curve(history)
        except FileNotFoundError:
            logger.warning("No training history found; skipping accuracy/loss curves.")

    return metrics


def plot_accuracy_curve(history: dict) -> None:
    """Plot and save training vs validation accuracy over epochs."""
    plt.figure(figsize=(8, 5))
    plt.plot(history["accuracy"], label="Train Accuracy")
    plt.plot(history["val_accuracy"], label="Validation Accuracy")
    plt.title("Model Accuracy Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.ACCURACY_GRAPH_PATH, dpi=150)
    plt.close()
    logger.info(f"Saved accuracy graph to {config.ACCURACY_GRAPH_PATH}")


def plot_loss_curve(history: dict) -> None:
    """Plot and save training vs validation loss over epochs."""
    plt.figure(figsize=(8, 5))
    plt.plot(history["loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Validation Loss")
    plt.title("Model Loss Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.LOSS_GRAPH_PATH, dpi=150)
    plt.close()
    logger.info(f"Saved loss graph to {config.LOSS_GRAPH_PATH}")


def plot_confusion_matrix(cm: np.ndarray) -> None:
    """Plot and save a heatmap of the confusion matrix."""
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(config.CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()
    logger.info(f"Saved confusion matrix to {config.CONFUSION_MATRIX_PATH}")


def plot_sample_predictions(x_test, y_true, y_pred, num_samples: int = 10) -> None:
    """Plot a grid of random test samples with predicted vs true labels."""
    indices = np.random.choice(len(x_test), num_samples, replace=False)

    plt.figure(figsize=(15, 4))
    for i, idx in enumerate(indices):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_test[idx].reshape(28, 28), cmap="gray")
        color = "green" if y_true[idx] == y_pred[idx] else "red"
        plt.title(f"True: {y_true[idx]} Pred: {y_pred[idx]}", color=color, fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(config.SAMPLE_PREDICTIONS_PATH, dpi=150)
    plt.close()
    logger.info(f"Saved sample predictions to {config.SAMPLE_PREDICTIONS_PATH}")


def plot_wrong_predictions(x_test, y_true, y_pred, num_samples: int = 10) -> None:
    """Plot a grid of misclassified test samples, if any exist."""
    wrong_indices = np.where(y_true != y_pred)[0]

    if len(wrong_indices) == 0:
        logger.info("No wrong predictions found; skipping wrong-predictions plot.")
        return

    num_samples = min(num_samples, len(wrong_indices))
    selected = np.random.choice(wrong_indices, num_samples, replace=False)

    plt.figure(figsize=(15, 4))
    for i, idx in enumerate(selected):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_test[idx].reshape(28, 28), cmap="gray")
        plt.title(f"True: {y_true[idx]} Pred: {y_pred[idx]}", color="red", fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(config.WRONG_PREDICTIONS_PATH, dpi=150)
    plt.close()
    logger.info(f"Saved wrong predictions to {config.WRONG_PREDICTIONS_PATH}")


if __name__ == "__main__":
    evaluate_model()
