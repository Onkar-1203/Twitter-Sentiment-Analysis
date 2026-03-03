"""
train_model.py - Trains multiple ML models for tweet sentiment classification.
Models: Logistic Regression, Linear SVC, Multinomial NB
Run: python train_model.py
"""
import os, time, joblib, json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, f1_score
from preprocessing import preprocess_dataframe

DATA_PATH   = "data/twitter_training.csv"
MODELS_DIR  = "models"
RANDOM_SEED = 42
TEST_SIZE   = 0.2
LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive", 3: "Irrelevant"}

def load_and_prepare_data():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH, header=None)
    df.columns = ["id", "topic", "sentiment", "text"]
    print(f"Raw rows: {len(df)}")
    print("Preprocessing tweets...")
    df = preprocess_dataframe(df)
    print(f"Clean rows: {len(df)}")
    print(df['sentiment'].value_counts())
    return df

def build_pipelines():
    tfidf = dict(max_features=50000, ngram_range=(1, 3), sublinear_tf=True,
                 min_df=2, max_df=0.95, analyzer="word", token_pattern=r"\b\w+\b")
    return {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf)),
            ("clf", LogisticRegression(max_iter=1000, C=5.0, solver="lbfgs",
                                       random_state=RANDOM_SEED, n_jobs=-1))]),
        "Linear SVC": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf)),
            ("clf", LinearSVC(C=1.0, max_iter=2000, random_state=RANDOM_SEED))]),
        "Multinomial NB": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf, use_idf=False)),
            ("clf", MultinomialNB(alpha=0.1))]),
    }

def evaluate_model(name, pipeline, X_train, X_test, y_train, y_test):
    print(f"\n{'='*50}\nTraining: {name}\n{'='*50}")
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="weighted")
    print(f"Train time: {time.time()-t0:.1f}s | Accuracy: {acc:.4f} | F1: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=list(LABEL_NAMES.values())))
    return {"name": name, "pipeline": pipeline, "accuracy": acc, "f1": f1}

def main():
    print("\n=== TWITTER SENTIMENT ANALYSIS - MODEL TRAINING ===\n")
    df = load_and_prepare_data()
    X, y = df["clean_text"], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}\n")

    results = [evaluate_model(n, p, X_train, X_test, y_train, y_test)
               for n, p in build_pipelines().items()]

    best = max(results, key=lambda r: r["f1"])
    print(f"\nBest model: {best['name']} (F1={best['f1']:.4f})")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best["pipeline"], os.path.join(MODELS_DIR, "best_model.pkl"))
    with open(os.path.join(MODELS_DIR, "model_meta.json"), "w") as f:
        json.dump({"model_name": best["name"], "accuracy": round(best["accuracy"],4),
                   "f1_weighted": round(best["f1"],4), "label_map": LABEL_NAMES}, f, indent=2)

    print("\nSUMMARY")
    print(f"{'Model':<25} {'Accuracy':>10} {'F1':>10}")
    print("-"*47)
    for r in sorted(results, key=lambda x: x["f1"], reverse=True):
        mark = " <- best" if r["name"] == best["name"] else ""
        print(f"{r['name']:<25} {r['accuracy']:>10.4f} {r['f1']:>10.4f}{mark}")
    print("\nTraining complete! Run api.py and app.py next.\n")

if __name__ == "__main__":
    main()