import os
import joblib
from src.train import train_model

MODEL_PATH = "models/spam_classifier.joblib"


def load_model():
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Training model automatically for live environment...")
        try:
            train_model()
        except Exception as e:
            print(f"Auto-training failed: {e}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model not found. Run python -m src.train first."
        )

    return joblib.load(MODEL_PATH)


def predict_message(message):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid message.")

    model = load_model()

    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]

    spam_probability = float(probabilities[1])

    return {
        "prediction": "SPAM" if prediction == 1 else "HAM",
        "spam_probability": spam_probability,
        "confidence": float(max(probabilities))
    }


if __name__ == "__main__":
    message = input("Enter your message: ")

    result = predict_message(message)

    print("\nPrediction:", result["prediction"])
    print(
        "Spam probability:",
        f"{result['spam_probability']:.2%}"
    )
