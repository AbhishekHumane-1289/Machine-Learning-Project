"""
main.py
-------
Command-line entry point that runs the full pipeline: train -> evaluate,
or lets you run prediction on a single image.

Usage:
    python -m src.main --mode train
    python -m src.main --mode evaluate
    python -m src.main --mode predict --image path/to/digit.png
    python -m src.main --mode full
"""

import argparse

from src.evaluate import evaluate_model
from src.predict import predict_from_path
from src.train import train_model
from src.utils import get_logger

logger = get_logger(__name__)


def run_train():
    logger.info("Running TRAIN pipeline...")
    train_model()


def run_evaluate():
    logger.info("Running EVALUATE pipeline...")
    evaluate_model()


def run_predict(image_path: str):
    logger.info(f"Running PREDICT pipeline on {image_path}...")
    result = predict_from_path(image_path)
    print("\n" + "=" * 40)
    print(f"Predicted Digit : {result['predicted_digit']}")
    print(f"Confidence      : {result['confidence']}%")
    print("=" * 40 + "\n")


def run_full():
    logger.info("Running FULL pipeline: train -> evaluate...")
    model, history, test_data = train_model()
    evaluate_model(model=model, test_data=test_data)


def main():
    parser = argparse.ArgumentParser(description="MNIST Digit Recognition Pipeline")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "evaluate", "predict", "full"],
        help="Pipeline stage to run.",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an image file (required for --mode predict).",
    )

    args = parser.parse_args()

    if args.mode == "train":
        run_train()
    elif args.mode == "evaluate":
        run_evaluate()
    elif args.mode == "predict":
        if not args.image:
            parser.error("--image is required when --mode predict")
        run_predict(args.image)
    elif args.mode == "full":
        run_full()


if __name__ == "__main__":
    main()
