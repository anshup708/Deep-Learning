"""Experiment 5: Effect of Hidden Layers and Hyperparameters on ANN Performance.

CSA3007 Deep Learning laboratory manual - Anshu Pal (24MIP10168).

Run it from PowerShell or the VS Code terminal:

    pip install -r requirements.txt
    python exp5_hyperparameters.py

Dataset: Breast Cancer Wisconsin (Diagnostic), 569 tumours, 30 features,
2 classes. It ships with scikit-learn, so no download is needed.

Configurations A to E are trained on the full training set. F and G are
trained on the first 80 rows only, on purpose: with 455 rows and 30 informative
features the task is easy enough that a large network barely overfits, so the
small subset is what makes the overfitting effect visible. F and G differ only
in dropout.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
FIG_DIR = "figures"

# name: hidden units, learning rate, dropout, epochs, batch size
CONFIGS = {
    "A": dict(units=[16], lr=0.01, dropout=0.0, epochs=40, batch=32),
    "B": dict(units=[64, 32], lr=0.001, dropout=0.0, epochs=40, batch=32),
    "C": dict(units=[128, 64, 32], lr=0.001, dropout=0.3, epochs=40, batch=32),
    "D": dict(units=[256, 256], lr=0.01, dropout=0.0, epochs=100, batch=8),
    "E": dict(units=[4], lr=0.001, dropout=0.0, epochs=3, batch=128),
}

# F and G use the same network; only dropout differs
SMALL_SET_CONFIGS = {
    "F": dict(units=[128, 64], lr=0.001, dropout=0.0, epochs=100, batch=8),
    "G": dict(units=[128, 64], lr=0.001, dropout=0.5, epochs=100, batch=8),
}
SMALL_SET_ROWS = 80


def build_model(cfg, n_features):
    net = [layers.Input(shape=(n_features,))]
    for units in cfg["units"]:
        net.append(layers.Dense(units, activation="relu"))
        if cfg["dropout"] > 0:
            net.append(layers.Dropout(cfg["dropout"]))
    net.append(layers.Dense(1, activation="sigmoid"))
    return models.Sequential(net)


def run_config(name, cfg, X_train, y_train, X_test, y_test):
    keras.utils.set_random_seed(SEED)  # same starting point for every configuration
    model = build_model(cfg, X_train.shape[1])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg["lr"]),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=cfg["epochs"],
        batch_size=cfg["batch"],
        verbose=0,
    )
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    pred = (model.predict(X_test, verbose=0).ravel() >= 0.5).astype(int)
    row = dict(
        name=name,
        train=history.history["accuracy"][-1],
        val=history.history["val_accuracy"][-1],
        test=acc,
        loss=loss,
        params=model.count_params(),
        history=history.history,
        cm=confusion_matrix(y_test, pred),
    )
    print(
        "{name}: train {train:.4f}  val {val:.4f}  test {test:.4f}  "
        "test loss {loss:.4f}  params {params}".format(**row)
    )
    return row


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    # 1. Load Breast Cancer Wisconsin: 569 tumours, 30 features, 2 classes
    data = load_breast_cancer()
    X = data.data.astype("float32")
    y = data.target.astype("int32")
    print("Samples:", X.shape[0], " Features:", X.shape[1])

    # 2. Split 80/20 and standardise with training statistics only
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype("float32")
    X_test = scaler.transform(X_test).astype("float32")
    print("Train:", X_train.shape, " Test:", X_test.shape)

    # 3. Configurations A to E on the full training set
    print("\nConfigurations A to E (full training set)")
    rows = []
    for name, cfg in CONFIGS.items():
        rows.append(run_config(name, cfg, X_train, y_train, X_test, y_test))

    # 4. Configurations F and G on the first 80 rows: with and without dropout
    print(f"\nConfigurations F and G ({SMALL_SET_ROWS} training rows, identical except dropout)")
    X_small, y_small = X_train[:SMALL_SET_ROWS], y_train[:SMALL_SET_ROWS]
    small_rows = []
    for name, cfg in SMALL_SET_CONFIGS.items():
        small_rows.append(run_config(name, cfg, X_small, y_small, X_test, y_test))

    # 5. Summary table
    print("\n{:<4} {:<10} {:>7} {:>7} {:>7} {:>10} {:>8}".format(
        "cfg", "hidden", "train", "val", "test", "test loss", "params"))
    for row in rows + small_rows:
        cfg = CONFIGS.get(row["name"]) or SMALL_SET_CONFIGS[row["name"]]
        print("{:<4} {:<10} {:>7.4f} {:>7.4f} {:>7.4f} {:>10.4f} {:>8}".format(
            row["name"], str(cfg["units"]), row["train"], row["val"], row["test"],
            row["loss"], row["params"]))

    # 6. Figure 5.1: validation accuracy and loss per epoch for A to E
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for row in rows:
        ax1.plot(row["history"]["val_accuracy"], label=row["name"])
        ax2.plot(row["history"]["val_loss"], label=row["name"])
    ax1.set_title("Validation accuracy per epoch (A to E)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("accuracy")
    ax1.legend()
    ax2.set_title("Validation loss per epoch (A to E)")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("loss")
    ax2.legend()
    fig.tight_layout()
    curves_path = os.path.join(FIG_DIR, "exp5_configs_A_to_E.png")
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)

    # 7. Figure 5.2: F against G, training solid and validation dashed
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for row in small_rows:
        ax1.plot(row["history"]["accuracy"], linestyle="-", label=row["name"] + " train")
        ax1.plot(row["history"]["val_accuracy"], linestyle="--", label=row["name"] + " val")
        ax2.plot(row["history"]["loss"], linestyle="-", label=row["name"] + " train")
        ax2.plot(row["history"]["val_loss"], linestyle="--", label=row["name"] + " val")
    ax1.set_title(f"Accuracy on {SMALL_SET_ROWS} rows: dropout 0.0 (F) vs 0.5 (G)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("accuracy")
    ax1.legend(fontsize=8)
    ax2.set_title(f"Loss on {SMALL_SET_ROWS} rows: dropout 0.0 (F) vs 0.5 (G)")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("loss")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    small_path = os.path.join(FIG_DIR, "exp5_overfitting_F_vs_G.png")
    fig.savefig(small_path, dpi=150)
    plt.close(fig)

    print("\nFigures written to:", curves_path, "and", small_path)


if __name__ == "__main__":
    main()
