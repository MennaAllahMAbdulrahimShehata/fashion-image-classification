"""Train a baseline network and a CNN on Fashion-MNIST.

Usage: python src/train.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def fit_and_predict(model, x_train, y_train, x_test, epochs, callbacks=()):
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=epochs, batch_size=64, validation_split=0.1,
              callbacks=list(callbacks), verbose=2)
    return np.argmax(model.predict(x_test, verbose=0), axis=1)


def main():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    tf.keras.utils.set_random_seed(42)
    baseline = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    base_pred = fit_and_predict(baseline, x_train, y_train, x_test, epochs=5)

    tf.keras.utils.set_random_seed(42)
    cnn = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    cnn_pred = fit_and_predict(cnn, x_train[..., None], y_train, x_test[..., None],
                               epochs=10, callbacks=[stop])

    print(f"\nBaseline accuracy: {(base_pred == y_test).mean():.4f}")
    print(f"CNN accuracy:      {(cnn_pred == y_test).mean():.4f}\n")
    print(classification_report(y_test, cnn_pred, target_names=CLASS_NAMES, digits=3))

    ConfusionMatrixDisplay.from_predictions(y_test, cnn_pred, display_labels=CLASS_NAMES,
                                            xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.title("CNN confusion matrix")
    plt.tight_layout()
    (ROOT / "assets").mkdir(exist_ok=True)
    plt.savefig(ROOT / "assets" / "confusion_matrix.png", dpi=140)

    MODELS.mkdir(exist_ok=True)
    cnn.save(MODELS / "fashion_cnn.keras")
    (MODELS / "class_names.json").write_text(json.dumps(CLASS_NAMES, indent=2))


if __name__ == "__main__":
    main()
