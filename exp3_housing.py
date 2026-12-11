"""Experiment 3: House Price Prediction Using ANN (California Housing).

CSA3007 Deep Learning laboratory manual - Anshu Pal (24MIP10168).

Run it from PowerShell or the VS Code terminal:

    pip install -r requirements.txt
    python exp3_housing.py

The script needs housing.csv (20,640 districts). If it is not next to this
file, it tries to download the original CSV once into ./data; if that fails it
falls back to the copy bundled with scikit-learn, which has the same 20,640
districts and the same 8 numeric features but no ocean_proximity column.
"""

import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
FIG_DIR = "figures"
DATA_DIR = "data"
LOCAL_CSV = "housing.csv"
HOUSING_URLS = [
    "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
    "https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv",
]


def download_housing():
    """Try each mirror, return the CSV text of the first one that answers."""
    os.makedirs(DATA_DIR, exist_ok=True)
    for url in HOUSING_URLS:
        try:
            print("Downloading housing.csv from", url)
            with urllib.request.urlopen(url, timeout=60) as response:
                text = response.read().decode("utf-8")
            with open(os.path.join(DATA_DIR, "housing.csv"), "w", encoding="utf-8") as handle:
                handle.write(text)
            return text
        except Exception as exc:  # noqa: BLE001
            print("  failed:", exc)
    return None


def load_housing():
    """Return (X as float32 array, y as float32 array, list of feature names)."""
    if os.path.exists(LOCAL_CSV):
        df = pd.read_csv(LOCAL_CSV)
    else:
        text = download_housing()
        if text is None:
            print("Falling back to the scikit-learn copy (8 numeric features, no ocean_proximity).")
            bunch = fetch_california_housing()
            X = bunch.data.astype("float32")
            y = bunch.target.astype("float32") * 100000.0  # the CSV target is in dollars
            return X, y, list(bunch.feature_names)
        from io import StringIO
        df = pd.read_csv(StringIO(text))

    # total_bedrooms has a few missing values: fill with the median
    df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())

    y = df["median_house_value"].values.astype("float32")
    X = df.drop(columns=["median_house_value"])
    if "ocean_proximity" in X.columns:
        X = pd.get_dummies(X, columns=["ocean_proximity"], dtype="float32")
    X = X.values.astype("float32")  # 13 features after one-hot encoding
    return X, y, list(df.drop(columns=["median_house_value"]).columns)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    # 1. Load California Housing: 20,640 districts, 8 numeric features
    X, y, names = load_housing()
    print("Districts:", X.shape[0], " Features:", X.shape[1])

    # 2. Split, then standardise with training statistics only
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype("float32")
    X_test = scaler.transform(X_test).astype("float32")

    # 3. Regression network: linear output, mean squared error
    model = models.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="linear"),
    ])
    model.summary()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=60,
        batch_size=64,
        verbose=2,
    )

    # 4. Evaluate: MAE, RMSE and R-squared on the test set
    pred = model.predict(X_test, verbose=0).ravel()
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)
    print("\nTest MAE      : ${:,.0f}".format(mae))
    print("Test RMSE     : ${:,.0f}".format(rmse))
    print("Test R-squared: {:.3f}".format(r2))

    # 5. Training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history.history["mae"], label="training")
    ax1.plot(history.history["val_mae"], label="validation")
    ax1.set_title("MAE per epoch")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("MAE (dollars)")
    ax1.legend()

    ax2.plot(history.history["loss"], label="training")
    ax2.plot(history.history["val_loss"], label="validation")
    ax2.set_title("MSE loss per epoch")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("MSE")
    ax2.legend()
    fig.tight_layout()
    curves_path = os.path.join(FIG_DIR, "exp3_curves.png")
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)

    # 6. Predicted against actual prices
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_test, pred, s=4, alpha=0.25)
    low, high = float(y_test.min()), float(y_test.max())
    ax.plot([low, high], [low, high], color="red", linewidth=1)
    ax.set_xlabel("actual price (dollars)")
    ax.set_ylabel("predicted price (dollars)")
    ax.set_title("Predicted vs actual (test set)")
    fig.tight_layout()
    scatter_path = os.path.join(FIG_DIR, "exp3_predicted_vs_actual.png")
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)

    print("\nFigures written to:", curves_path, "and", scatter_path)


if __name__ == "__main__":
    main()
