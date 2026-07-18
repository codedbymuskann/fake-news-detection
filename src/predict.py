"""
predict.py
Loads the trained model + vectorizer and exposes predict_news()
for use by the Streamlit app (or any other caller).
"""

import os
import joblib

from preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

_model = None
_vectorizer = None


def _load_artifacts():
    global _model, _vectorizer
    if _model is None or _vectorizer is None:
        _model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
        _vectorizer = joblib.load(os.path.join(MODEL_DIR, "vectorizer.pkl"))
    return _model, _vectorizer


def predict_news(text: str):
    """
    Predicts whether a piece of news text is REAL or FAKE.

    Returns:
        label (str): "REAL" or "FAKE"
        confidence (float): probability (0-1) of the predicted class
    """
    model, vectorizer = _load_artifacts()

    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])

    prediction = model.predict(vec)[0]
    probabilities = model.predict_proba(vec)[0]
    confidence = probabilities[prediction]

    label = "REAL" if prediction == 1 else "FAKE"
    return label, round(float(confidence) * 100, 2)


if __name__ == "__main__":
    sample = "Scientists discover new method to generate clean energy from ocean waves."
    label, conf = predict_news(sample)
    print(f"Prediction: {label} ({conf}% confidence)")
