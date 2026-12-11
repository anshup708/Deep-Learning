"""Experiment 1: Handwritten Digit Recognition Using ANN (MNIST).

CSA3007 Deep Learning laboratory manual - Anshu Pal (24MIP10168).

Run it from PowerShell or the VS Code terminal:

    pip install -r requirements.txt
    python exp1_mnist.py

The script downloads MNIST on first use (about 11 MB), trains the network,
prints the metrics and saves two figures in ./figures.
"""

import os

import matplotlib
matplotlib.use("Agg")  # headless-safe: works in VS Code, PowerShell, notebooks
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

SEED = 42
FIG_DIR = "figures"


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    # 1. Load MNIST: 60,000 training and 10,000 test images
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # 2. Flatten 28x28 images to 784 values and scale pixels to [0, 1]
    x_train = x_train.reshape(60000, 784).astype("float32") / 255.0
    x_test = x_test.reshape(10000, 784).astype("float32") / 255.0

    # 3. Build the ANN: 784 -> 128 -> 64 -> 10
    model = models.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.summary()

    # 4. Compile with Adam and cross-entropy loss
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # 5. Train, keeping 10% of the training data for validation
    history = model.fit(
        x_train, y_train,
        validation_split=0.1,
        epochs=8,
        batch_size=128,
        verbose=2,
    )

    # 6. Evaluate on the unseen test set
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print("Test loss    :", round(float(test_loss), 4))
    print("Test accuracy:", round(float(test_acc), 4))

    # 7. Predict the digit for every test image
    prob = model.predict(x_test, verbose=0)
    pred = np.argmax(prob, axis=1)
    print("Predicted:", pred[:10])
    print("Actual   :", y_test[:10])
    print("Correct in the first ten:", int((pred[:10] == y_test[:10]).sum()), "/ 10")

    # 8. Per-digit accuracy from the confusion matrix
    cm = confusion_matrix(y_test, pred, labels=list(range(10)))
    per_digit = cm.diagonal() / cm.sum(axis=1)
    print("\nPer-digit accuracy:")
    for digit, acc in enumerate(per_digit):
        print(f"  digit {digit}: {acc * 100:.2f}%")

    # 9. Accuracy and loss per epoch
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history.history["accuracy"], label="training")
    ax1.plot(history.history["val_accuracy"], label="validation")
    ax1.set_title("Accuracy per epoch")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("accuracy")
    ax1.legend()

    ax2.plot(history.history["loss"], label="training")
    ax2.plot(history.history["val_loss"], label="validation")
    ax2.set_title("Loss per epoch")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("loss")
    ax2.legend()

    fig.tight_layout()
    curves_path = os.path.join(FIG_DIR, "exp1_curves.png")
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)

    # 10. Confusion matrix
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=list(range(10))).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("MNIST confusion matrix (10,000 test images)")
    fig.tight_layout()
    cm_path = os.path.join(FIG_DIR, "exp1_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    print("\nFigures written to:", curves_path, "and", cm_path)


if __name__ == "__main__":
    main()
