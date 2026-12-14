from pathlib import Path

import joblib
from flask import Flask, jsonify, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "phishing_model.joblib"

if not MODEL_PATH.is_file():
    raise RuntimeError(
        f"Model file not found at {MODEL_PATH}. Run 'python train.py' first."
    )

model = joblib.load(MODEL_PATH)
if not hasattr(model, "predict_proba") or not hasattr(model, "predict"):
    raise RuntimeError("The loaded model does not support probability predictions.")

classes = list(model.classes_)
if 1 not in classes:
    raise RuntimeError("The loaded model does not contain phishing class 1.")
PHISHING_CLASS_INDEX = classes.index(1)

app = Flask(__name__)


@app.get("/")
def health() -> tuple:
    return jsonify({"status": "online"}), 200


@app.post("/predict")
def predict() -> tuple:
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be JSON with a 'message' field."}), 400

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "'message' must be a non-empty string."}), 400

    cleaned_message = message.strip()
    probabilities = model.predict_proba([cleaned_message])[0]
    prediction = int(model.predict([cleaned_message])[0])
    phishing_probability = float(probabilities[PHISHING_CLASS_INDEX])
    predicted_class_index = classes.index(prediction)
    confidence = float(probabilities[predicted_class_index])
    is_phishing = prediction == 1

    return jsonify(
        {
            "is_phishing": is_phishing,
            "label": "phishing" if is_phishing else "legitimate",
            "confidence": confidence,
            "phishing_probability": phishing_probability,
        }
    ), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
