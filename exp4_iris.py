"""Experiment 4: Multiclass Flower Classification Using ANN (Iris).

CSA3007 Deep Learning laboratory manual - Anshu Pal (24MIP10168).

Run it from PowerShell or the VS Code terminal:

    pip install -r requirements.txt
    python exp4_iris.py

Iris ships with scikit-learn, so no download is needed.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.datasets import load_iris
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
FIG_DIR = "figures"


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    # 1. Load Iris: 150 flowers, 4 measurements, 3 species
    iris = load_iris()
    X, y = iris.data.astype("float32"), iris.target

    # 2. Split, scale, and one-hot encode the labels
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype("float32")
    X_test = scaler.transform(X_test).astype("float32")

    y_train_oh = keras.utils.to_categorical(y_train, 3)
    y_test_oh = keras.utils.to_categorical(y_test, 3)

    # 3. ANN with a softmax output over the three species
    model = models.Sequential([
        layers.Input(shape=(4,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(3, activation="softmax"),
    ])
    model.summary()

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        X_train, y_train_oh,
        validation_split=0.2,
        epochs=80,
        batch_size=8,
        verbose=2,
    )

    # 4. Evaluate and show the predicted species
    loss, acc = model.evaluate(X_test, y_test_oh, verbose=0)
    prob = model.predict(X_test, verbose=0)
    pred = np.argmax(prob, axis=1)

    print("\nTest loss    :", round(float(loss), 4))
    print("Test accuracy:", round(float(acc), 4))
    print("Correct      :", int((pred == y_test).sum()), "of", len(y_test), "flowers")

    cm = confusion_matrix(y_test, pred)
    print("\nConfusion matrix (rows: true, cols: predicted)")
    print(cm)

    print("\nPredicted:", [iris.target_names[i] for i in pred[:6]])
    print("Actual   :", [iris.target_names[i] for i in y_test[:6]])

    # 5. Figures: training curves and the confusion matrix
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
    curves_path = os.path.join(FIG_DIR, "exp4_curves.png")
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(cm, display_labels=list(iris.target_names)).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Iris confusion matrix (45 test flowers)")
    fig.tight_layout()
    cm_path = os.path.join(FIG_DIR, "exp4_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    print("\nFigures written to:", curves_path, "and", cm_path)


if __name__ == "__main__":
    main()
