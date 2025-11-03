from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import joblib, json
from pathlib import Path
from datetime import datetime
import csv, os

# --- load artifacts once ---
tfidf = joblib.load("models/tfidf.pkl")
clf = joblib.load("models/clf.pkl")
with open("models/config.json") as f:
    BEST_T = float(json.load(f)["best_threshold"])

app = FastAPI(title="Spam Detector", version="1.0.0")

# Ensure logs are saved right next to app.py
BASE_DIR = Path(__file__).parent
LOG_PATH = BASE_DIR / "logs.csv"

class TextIn(BaseModel):
    text: str

class FeedbackIn(BaseModel):
    text: str
    true_label: int  # 0=ham, 1=spam

def clean(t: str) -> str:
    return t.lower().strip()

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/predict")
def predict(payload: TextIn, threshold: Optional[float] = None):
    text = clean(payload.text)
    X = tfidf.transform([text])
    prob = float(clf.predict_proba(X)[0, 1])
    T = float(threshold) if threshold is not None else BEST_T
    label = "spam" if prob >= T else "ham"
    return {"prob": prob, "label": label, "threshold": T}

@app.post("/feedback")
def feedback(payload: FeedbackIn):
    X = tfidf.transform([clean(payload.text)])
    prob = float(clf.predict_proba(X)[0, 1])
    pred = 1 if prob >= BEST_T else 0

    header = ["timestamp", "text", "true_label", "pred_prob", "pred_label", "threshold"]
    row = [datetime.utcnow().isoformat(), payload.text, int(payload.true_label), prob, pred, BEST_T]

    write_header = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        w.writerow(row)
    return {"ok": True, "log_path": str(LOG_PATH)}