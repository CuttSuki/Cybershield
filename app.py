import json
import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from google import genai
from google.genai import errors, types


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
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

GEMINI_MODEL = os.getenv("GEMINI_MODEL")
FEEDBACK_PROMPT = """Return exactly two plain sentences separated by a single pipe:
evaluation|recommendation
Use at most 30 words per sentence. Omit headings, labels and formatting.

First, assess whether the classifier scores support the label. A phishing
probability above 0.5 favors phishing. Never describe that as low risk or neutral.
Express uncertainty near 0.5. Only suggest possible neutrality for a confident
legitimate classification.

Second, give one practical next step proportional to the risk. For likely neutral
results avoid unnecessary alarm. For suspicious or uncertain results advise
independent verification through a trusted channel.

You only have classifier scores, not the message. Do not invent details or
guarantee safety. Never suggest opening links or sharing secrets.
Classifier output: """


def get_ai_feedback(scores: dict) -> dict:
    feedback = {"ai_evaluation": None, "ai_recommendation": None}
    key = os.getenv("API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key or not GEMINI_MODEL:
        return feedback

    try:
        with genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                # Gemini requires a deadline of at least 10 seconds.
                timeout=12_000, retry_options=types.HttpRetryOptions(attempts=1)
            ),
        ) as client:
            response = client.models.generate_content(
                model=GEMINI_MODEL, contents=FEEDBACK_PROMPT + json.dumps(scores)
            )
        parts = [part.strip() for part in (response.text or "").split("|")]
        if len(parts) == 2 and all(parts):
            feedback["ai_evaluation"], feedback["ai_recommendation"] = parts
        else:
            app.logger.warning("Expected two nonempty Gemini answers separated by |")
    except errors.APIError as exc:
        reason = str(exc.message).replace(key, "[redacted]").splitlines()
        app.logger.warning(
            "Gemini %s %s: %s", exc.code, exc.status, reason[0][:300] if reason else ""
        )
    except Exception as exc:
        app.logger.warning("Gemini client unavailable (%s)", type(exc).__name__)
    return feedback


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

    scores = {
        "is_phishing": is_phishing,
        "label": "phishing" if is_phishing else "legitimate",
        "confidence": confidence,
        "phishing_probability": phishing_probability,
    }
    return jsonify({**scores, **get_ai_feedback(scores)}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
