# Spam Detector API (TF-IDF + Logistic Regression) (ramo's ediction)

## короче влкючаешь локально
```bash
python -m venv venv && source venv/bin/activate   # (Windows: venv\Scripts\activate)
pip install -r requirements.txt
uvicorn app:app --reload --port 8000