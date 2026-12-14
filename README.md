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

```bash
flask --app app run
curl http://127.0.0.1:5000/
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"message":"Verify your account and send your OTP now"}'
```

## Render

1. Push this directory to a Git repository, including
   `phishing_model.joblib`.
2. Create a Render Web Service from the repository.
3. Select the Python environment. Render should install `requirements.txt`.
4. Use `gunicorn app:app` as the start command.
5. The health endpoint is `/`.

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
  label, confidence, and phishing probability.
