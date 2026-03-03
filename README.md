# 🐦 Twitter Sentiment Analysis

> Industry-level NLP project: classify tweets as **Positive**, **Negative**, **Neutral**, or **Irrelevant** using scikit-learn, FastAPI, and Streamlit.

**✅ Results: 89.55% Accuracy | 89.53% F1 Score | Trained on 74,682 tweets**

---

## 📁 Project Structure

```
twitter-sentiment-analysis/
├── data/
│   └── twitter_training.csv       # Raw dataset (74K tweets, 32 topics)
├── models/
│   ├── best_model.pkl             # Trained model (auto-saved after training)
│   └── model_meta.json            # Accuracy, F1, model name
├── preprocessing.py               # Tweet cleaning pipeline
├── train_model.py                 # Model training & comparison
├── api.py                         # FastAPI REST backend
├── app.py                         # Streamlit dashboard
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train_model.py
```
Compares 3 models and saves the best one automatically.

### 3. Start the API
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
Swagger UI → http://localhost:8000/docs

### 4. Launch the dashboard
```bash
streamlit run app.py
```
Dashboard → http://localhost:8501

---

## 🧠 ML Pipeline

### Preprocessing (`preprocessing.py`)
| Step | Description |
|------|-------------|
| URL removal | Strips all http links |
| Mention removal | Removes @username tags |
| Hashtag normalization | `#Love` → `love` |
| Slang expansion | `idk` → `i do not know` |
| Elongation fix | `sooooo` → `so` |
| Stopword removal | Keeps sentiment words (not, never, no) |
| ASCII normalization | Removes emojis and non-ASCII chars |

### Feature Engineering
- **TF-IDF Vectorizer**: 50,000 features, 1–3 ngrams, sublinear TF scaling

### Model Comparison
| Model | Accuracy | F1 Score |
|-------|----------|----------|
| **Linear SVC** | **89.55%** | **89.53%** |
| Logistic Regression | 87.97% | 87.93% |
| Multinomial NB | 78.21% | 77.89% |

---

## 🌐 API Reference

### `POST /predict` — Single tweet
```json
// Request
{ "text": "I love the new iPhone update!" }

// Response
{
  "original_text": "I love the new iPhone update!",
  "clean_text": "love new iphone update",
  "sentiment": "Positive",
  "emoji": "😊",
  "color": "#22c55e",
  "confidence_scores": { "Positive": 0.94, "Negative": 0.02, "Neutral": 0.03, "Irrelevant": 0.01 },
  "processing_time_ms": 3.2
}
```

### `POST /predict/batch` — Up to 100 tweets
```json
// Request
{ "tweets": ["Great product!", "Terrible experience.", "The sky is blue."] }
```

### `GET /health` — API health check  
### `GET /model/info` — Model metadata

---

## 📊 Dashboard Features

| Mode | Features |
|------|---------|
| **Single Tweet** | Real-time prediction, confidence bar chart, preprocessing preview |
| **Batch Analysis** | Upload CSV, bulk analyze, pie chart, histogram, download results |
| **Dataset Explorer** | EDA: distributions, top topics, sentiment-by-topic breakdown |

---

## 📈 Dataset

- **74,682 tweets** across **32 topics** (Borderlands, Amazon, PS5, NBA2K, CS-GO, etc.)
- **Classes:** Negative 30% / Positive 28% / Neutral 24% / Irrelevant 17%

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| ML | scikit-learn (Linear SVC, TF-IDF) |
| API | FastAPI + Pydantic + Uvicorn |
| Dashboard | Streamlit + Plotly |
| Data | Pandas + NumPy |

---

## 📝 License

MIT License — free to use for portfolio and commercial projects.