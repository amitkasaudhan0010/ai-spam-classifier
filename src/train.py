import os
import zipfile
import urllib.request
import ssl
import contextlib
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/"
    "228/sms+spam+collection.zip"
)

DATA_DIR = "data"
MODEL_DIR = "models"
ZIP_PATH = os.path.join(DATA_DIR, "sms_spam.zip")
DATA_PATH = os.path.join(DATA_DIR, "SMSSpamCollection")
MODEL_PATH = os.path.join(MODEL_DIR, "spam_classifier.joblib")


def load_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        print("Downloading SMS Spam dataset...")
        ctx = ssl._create_unverified_context()
        with contextlib.closing(urllib.request.urlopen(DATA_URL, context=ctx)) as response, open(ZIP_PATH, 'wb') as out_file:
            out_file.write(response.read())

        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(DATA_DIR)

    df = pd.read_csv(
        DATA_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8"
    )

    df = df.dropna()
    df["label"] = df["label"].map({
        "ham": 0,
        "spam": 1
    })

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    return df


def train_model():
    df = load_dataset()

    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ])

    print("Training model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nModel Evaluation")
    print("----------------")
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Ham", "Spam"]
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved successfully!")
    print(f"Dataset records: {len(df)}")
    print(f"Model location: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
