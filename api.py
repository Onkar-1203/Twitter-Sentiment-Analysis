"""
api.py - FastAPI Backend for Twitter Sentiment Analysis
Run: uvicorn api:app --host 0.0.0.0 --port 8000 --reload
Docs: http://localhost:8000/docs
"""
import os, json, time
import joblib, numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from typing import List
from preprocessing import clean_tweet

MODEL_PATH = os.path.join("models", "best_model.pkl")
META_PATH  = os.path.join("models", "model_meta.json")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Run 'python train_model.py' first.")
model = joblib.load(MODEL_PATH)
with open(META_PATH) as f:
    meta = json.load(f)

LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive", 3: "Irrelevant"}
EMOJI_MAP  = {"Positive": "😊", "Negative": "😠", "Neutral": "😐", "Irrelevant": "🔇"}
COLOR_MAP  = {"Positive": "#22c55e", "Negative": "#ef4444", "Neutral": "#f59e0b", "Irrelevant": "#6b7280"}

app = FastAPI(title="Twitter Sentiment Analysis API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class TweetRequest(BaseModel):
    text: str
    @field_validator("text")
    @classmethod
    def not_empty(cls, v):
        if not v.strip(): raise ValueError("Tweet text cannot be empty")
        return v

class BatchRequest(BaseModel):
    tweets: List[str]
    @field_validator("tweets")
    @classmethod
    def max_100(cls, v):
        if len(v) > 100: raise ValueError("Max 100 tweets per batch")
        return v

def run_prediction(text: str) -> dict:
    t0 = time.time()
    cleaned = clean_tweet(text) or text.lower()
    label_idx = int(model.predict([cleaned])[0])
    sentiment = LABEL_MAP[label_idx]
    try:
        probs = model.predict_proba([cleaned])[0]
        scores = {LABEL_MAP[i]: round(float(p), 4) for i, p in enumerate(probs)}
    except AttributeError:
        df_vals = model.decision_function([cleaned])[0]
        e = np.exp(df_vals - df_vals.max())
        probs = e / e.sum()
        scores = {LABEL_MAP[i]: round(float(p), 4) for i, p in enumerate(probs)}
    return {"original_text": text, "clean_text": cleaned, "sentiment": sentiment,
            "emoji": EMOJI_MAP[sentiment], "color": COLOR_MAP[sentiment],
            "confidence_scores": scores, "processing_time_ms": round((time.time()-t0)*1000, 2)}

@app.get("/")
def root(): return {"message": "Twitter Sentiment API — visit /docs"}

@app.get("/health")
def health(): return {"status": "ok", "model": meta.get("model_name"), "version": "1.0.0"}

@app.get("/model/info")
def model_info(): return meta

@app.post("/predict")
def predict(req: TweetRequest):
    try: return run_prediction(req.text)
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    from collections import Counter
    results = [run_prediction(t) for t in req.tweets]
    counts = Counter(r["sentiment"] for r in results)
    return {"total": len(results), "distribution": dict(counts),
            "dominant_sentiment": counts.most_common(1)[0][0], "results": results}