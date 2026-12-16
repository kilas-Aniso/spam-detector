"""Step 3: load the saved model and classify a message."""
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).parent / "model.joblib"

# Load once when this file is imported, not on every prediction.
_model = joblib.load(MODEL_PATH)


def predict(text: str) -> dict:
    """Return {"label": "spam" or "ham", "spam_probability": 0.0-1.0}."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")

    probabilities = _model.predict_proba([text])[0]
    spam_index = list(_model.classes_).index("spam")
    spam_probability = float(probabilities[spam_index])

    return {
        "label": str(_model.predict([text])[0]),  # plain str, not a NumPy type
        "spam_probability": round(spam_probability, 3),
    }


if __name__ == "__main__":
    import sys

    print(predict(" ".join(sys.argv[1:])))
