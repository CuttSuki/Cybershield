# CyberShield Phishing Detection API

A lightweight Flask API backed by a TF-IDF and SGD classification pipeline. The
CSV is expected to use the columns `id,text,language,label,source,is_simulated`.
Labels `Phishing` and `Spam` are treated as phishing; `Likely Legitimate` is
treated as legitimate.

## Train locally

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
python train.py
# Optional mini-batch and constant learning-rate overrides:
python train.py --batch-size 32 --lr 0.01
```

Training runs the SGD classifier for 15 mini-batch epochs and creates
`phishing_model.joblib`, `epoch_report.csv`, `training_curves.png`,
`evaluation_report.txt`, and `confusion_matrix.png`. The web process only loads
the model and does not import training-only pandas or matplotlib modules.

Create the optional offline MIT App Inventor trainer dataset with:

```bash
python export_mit_dataset.py
```

This writes `mit_appinventor_dataset.csv` with the columns `text,label` and the
labels `phishing` and `legitimate`.

## Run and test

Copy `.env.example` to `.env` if needed and fill in `API_KEY` with your Gemini key.
For deployment, set both `GEMINI_MODEL` and `API_KEY` in the server environment.
Environment values take precedence over the local file. Restart Flask after edits.
Keep the key out of source control and client applications.
With both settings, each valid prediction makes one Gemini request.
The server splits `evaluation|recommendation` into two fields. Missing,
empty or extra parts leave both AI fields null without a second request.

```bash
flask --app app run
curl http://127.0.0.1:5000/
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"message":"Verify your account and send your OTP now"}'
```

## Render

Use the existing Render web service. In its Environment settings, set
`GEMINI_MODEL=gemini-3.5-flash-lite` and store `API_KEY` as a secret.
The local `.env` file stays out of Git. Without these settings the local
classifier still runs, but both AI fields are null.

`render.yaml` describes the Python service on `main`, including the Gunicorn
start command and the `/` health check. If the service is managed manually,
keep its dashboard settings in sync. Before linking a Blueprint, confirm
the service name matches the existing service and review the proposed changes.

For a free instance, allow cold-start time when sending the first request.

## PythonAnywhere

From a Bash console:

```bash
cd ~/your-project-directory
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

In the PythonAnywhere **Web** tab, create a manual Python/Flask web app using
the same Python version, set its virtualenv to
`/home/<username>/your-project-directory/.venv`, and update the WSGI
configuration to load the application:

```python
import sys

project_home = "/home/<username>/your-project-directory"
if project_home not in sys.path:
    sys.path.insert(0, project_home)

from app import app as application
```

Reload the web app after uploading a new CSV or model.

## API

- `GET /` returns `{"status":"online"}`.
- `POST /predict` accepts `{"message":"some text"}` and returns a phishing
  boolean, label, confidence, phishing probability, `ai_evaluation` and
  `ai_recommendation`. Gemini receives only the four classifier values.
  It can interpret low risk as possibly neutral but cannot review the wording.
  Missing credentials or failed generations leave the affected AI fields
  as JSON `null` while preserving the local prediction.
