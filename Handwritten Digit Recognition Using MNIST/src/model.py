"""
model.py
--------
Defines the neural network architecture(s) used for MNIST digit
classification and compiles them with the configured optimizer/loss.

Two architectures are available (see config.MODEL_ARCHITECTURE):

  "cnn"   (default) - A small convolutional network. Convolutions give
            the model translation/shape invariance, which is what
            correctly separates visually similar digit pairs like
            4/9, 1/7, 3/8, and 5/6 — a plain dense network has no
            spatial awareness and confuses these far more often.

  "dense" - The original fully-connected architecture
            (Flatten -> Dense(256) -> Dense(128) -> Dense(64) -> Dense(10)).
            Kept available for comparison/education; noticeably less
            accurate on confusable digit pairs.
"""

from tensorflow.keras import Input
from tensorflow.keras.layers import (
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
)
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam

from src import config
from src.utils import get_logger

logger = get_logger(__name__)


def build_model():
    """
    Build and compile the model configured by config.MODEL_ARCHITECTURE.

    Returns:
        A compiled tf.keras.Model instance.
    """
    architecture = getattr(config, "MODEL_ARCHITECTURE", "cnn").lower()

    if architecture == "dense":
        model = build_dense_model()
    else:
        model = build_cnn_model()

    logger.info("Model built and compiled successfully.")
    model.summary(print_fn=logger.info)

    return model


def build_cnn_model() -> Model:
    """
    Build a small convolutional neural network:

        Input -> Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool
              -> Flatten -> Dense(128, relu) -> Dropout
              -> Dense(10, softmax)

    This architecture typically reaches ~99% test accuracy on MNIST
    (vs. ~97-98% for the dense-only network) and is substantially more
    robust to shifted/rotated/differently-centered real-world input,
    which is exactly what drives down confusion between visually
    similar digits.
    """
    logger.info("Building CNN architecture...")

    inputs = Input(
        shape=(config.IMAGE_SIZE, config.IMAGE_SIZE, config.NUM_CHANNELS),
        name="input_image",
    )

    x = Conv2D(32, (3, 3), activation="relu", padding="same", name="conv_32")(inputs)
    x = MaxPooling2D((2, 2), name="pool_1")(x)

    x = Conv2D(64, (3, 3), activation="relu", padding="same", name="conv_64")(x)
    x = MaxPooling2D((2, 2), name="pool_2")(x)

    x = Flatten(name="flatten")(x)
    x = Dense(128, activation="relu", name="dense_128")(x)
    x = Dropout(0.4, name="dropout_1")(x)

    outputs = Dense(config.NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="mnist_cnn_classifier")
    return compile_model(model)


def build_dense_model() -> Model:
    """
    Build the original fully-connected neural network:

        Input -> Flatten -> Dense(256, relu) -> Dropout
              -> Dense(128, relu) -> Dropout
              -> Dense(64, relu)
              -> Dense(10, softmax)
    """
    logger.info("Building dense (fully-connected) architecture...")

    inputs = Input(
        shape=(config.IMAGE_SIZE, config.IMAGE_SIZE, config.NUM_CHANNELS),
        name="input_image",
    )

    x = Flatten(name="flatten")(inputs)

    x = Dense(256, activation="relu", name="dense_256")(x)
    x = Dropout(0.3, name="dropout_1")(x)

    x = Dense(128, activation="relu", name="dense_128")(x)
    x = Dropout(0.3, name="dropout_2")(x)

    x = Dense(64, activation="relu", name="dense_64")(x)

    outputs = Dense(config.NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="mnist_dense_classifier")
    return compile_model(model)


def compile_model(model: Model) -> Model:
    """Compile the given model with the Adam optimizer and cross-entropy loss."""
    optimizer = Adam(learning_rate=config.LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    build_model()
