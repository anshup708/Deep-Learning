"""Experiment 2: Email / SMS Spam Classification Using ANN.

CSA3007 Deep Learning laboratory manual - Anshu Pal (24MIP10168).

Run it from PowerShell or the VS Code terminal:

    pip install -r requirements.txt
    python exp2_spam.py

The script needs the SMS Spam Collection (5,572 messages). If sms.tsv is not
next to this file it downloads the archive from the UCI ML Repository once and
caches it in ./data. Keep the machine online for the first run.
"""

import io
import os
import re
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

SEED = 42
FIG_DIR = "figures"
DATA_DIR = "data"
LOCAL_TSV = "sms.tsv"
SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def load_sms():
    """Return a DataFrame with columns label ('ham'/'spam') and message."""
    if os.path.exists(LOCAL_TSV):
        df = pd.read_csv(LOCAL_TSV, sep="\t", header=None, names=["label", "message"])
        return df

    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        print("Downloading the SMS Spam Collection from the UCI repository ...")
        with urllib.request.urlopen(SMS_URL, timeout=60) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            name = next(n for n in archive.namelist() if n.lower().endswith("smsspamcollection"))
            raw = archive.read(name)
        lines = raw.decode("utf-8", errors="replace").splitlines()
        rows = []
        for line in lines:
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2:
                rows.append(parts)
        df = pd.DataFrame(rows, columns=["label", "message"])
        df.to_csv(os.path.join(DATA_DIR, "sms.tsv"), sep="\t", header=False, index=False)
        return df
    except Exception as exc:  # noqa: BLE001 - report the fix, do not crash silently
        raise SystemExit(
            "Could not download the SMS Spam Collection.\n"
            f"  reason: {exc}\n"
            "Fix: download sms.tsv from https://archive.ics.uci.edu/dataset/228/sms+spam+collection\n"
            "     and place it in the same folder as this script."
        )


def clean(text):
    """Lower case, keep letters only, collapse repeated spaces."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    # 1. Load the SMS Spam Collection and map ham -> 0, spam -> 1
    df = load_sms()
    df["label"] = df["label"].str.strip().map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label"])
    print("Messages:", len(df))
    print("Spam share: {:.2f}%".format(100 * df["label"].mean()))

    # 2. Clean every message
    df["clean"] = df["message"].apply(clean)

    # 3. Feature extraction: TF-IDF over the 2,000 best words
    vectorizer = TfidfVectorizer(max_features=2000, stop_words="english")
    X = vectorizer.fit_transform(df["clean"]).toarray().astype("float32")
    y = df["label"].values.astype("int32")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print("Train:", X_train.shape, " Test:", X_test.shape)

    # 4. ANN with one sigmoid output neuron
    model = models.Sequential([
        layers.Input(shape=(X.shape[1],)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.summary()

    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=10,
        batch_size=32,
        verbose=2,
    )

    # 5. Threshold the probability at 0.5 and report the metrics
    prob = model.predict(X_test, verbose=0).ravel()
    pred = (prob >= 0.5).astype(int)

    cm = confusion_matrix(y_test, pred)
    print("\nConfusion matrix (rows: true, cols: predicted)")
    print(cm)
    print("\nClassification report")
    print(classification_report(y_test, pred, target_names=["ham", "spam"], digits=4))

    tn, fp, fn, tp = cm.ravel()
    print("True negatives  (ham called ham)  :", tn)
    print("False positives (ham called spam) :", fp)
    print("False negatives (spam missed)     :", fn)
    print("True positives  (spam called spam):", tp)

    # 6. Figures: training curves and the confusion matrix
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
    curves_path = os.path.join(FIG_DIR, "exp2_curves.png")
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Spam classifier confusion matrix")
    fig.tight_layout()
    cm_path = os.path.join(FIG_DIR, "exp2_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    print("\nFigures written to:", curves_path, "and", cm_path)


if __name__ == "__main__":
    main()
