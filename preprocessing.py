"""
preprocessing.py
----------------
Tweet cleaning and text preprocessing pipeline.
Handles: URLs, mentions, hashtags, emojis, slang, stopwords.
"""

import re
import string

# ---------------------------------------------------------------------------
# Slang / abbreviation dictionary (common in tweets)
# ---------------------------------------------------------------------------
SLANG_DICT = {
    "u": "you", "r": "are", "ur": "your", "n": "and", "luv": "love",
    "lol": "laughing out loud", "omg": "oh my god", "btw": "by the way",
    "imo": "in my opinion", "imho": "in my humble opinion", "tbh": "to be honest",
    "ngl": "not gonna lie", "smh": "shaking my head", "irl": "in real life",
    "dm": "direct message", "rt": "retweet", "pls": "please", "plz": "please",
    "thx": "thanks", "ty": "thank you", "gr8": "great", "b4": "before",
    "2": "to", "4": "for", "bc": "because", "cuz": "because", "gonna": "going to",
    "wanna": "want to", "gotta": "got to", "kinda": "kind of", "sorta": "sort of",
    "idk": "i do not know", "ily": "i love you", "ikr": "i know right",
    "brb": "be right back", "afk": "away from keyboard", "gg": "good game",
    "nvm": "never mind", "wtf": "what the heck", "fyi": "for your information",
    "asap": "as soon as possible", "rn": "right now", "atm": "at the moment",
    "tho": "though", "thru": "through", "w/": "with", "w/o": "without",
}

# Minimal stopwords (intentionally keep sentiment words like "not", "no", "never")
STOPWORDS = {
    "the", "a", "an", "is", "it", "in", "on", "at", "to", "for",
    "of", "and", "or", "but", "so", "yet", "this", "that", "these",
    "those", "i", "my", "me", "we", "our", "you", "your", "he", "she",
    "his", "her", "they", "their", "them", "its", "be", "am", "are",
    "was", "were", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "shall", "may", "might",
    "must", "can", "just", "also", "then", "than", "when", "where",
    "which", "who", "what", "how", "all", "each", "every", "both",
    "few", "more", "most", "other", "some", "such", "own", "same",
    "as", "if", "up", "out", "about", "into", "through", "with",
}


def clean_tweet(text: str) -> str:
    """
    Full cleaning pipeline for a single tweet.
    Returns lowercased, cleaned, normalized text.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)          # Remove URLs
    text = re.sub(r"@\w+", "", text)                       # Remove mentions
    text = re.sub(r"#(\w+)", r"\1", text)                  # Hashtag -> word
    text = re.sub(r"^rt\s+", "", text)                     # Remove RT prefix
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)             # Elongated words
    text = re.sub(r"&amp;|&lt;|&gt;|&quot;|&#39;", " ", text)  # HTML entities
    text = text.encode("ascii", "ignore").decode("ascii")  # Remove non-ASCII / emojis
    text = re.sub(r"[^\w\s']", " ", text)                  # Remove punctuation

    tokens = text.split()
    tokens = [SLANG_DICT.get(tok, tok) for tok in tokens]  # Expand slang
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]  # Stopwords

    return " ".join(tokens).strip()


def preprocess_dataframe(df):
    """
    Apply full preprocessing pipeline to a DataFrame.
    Expects columns: ['id', 'topic', 'sentiment', 'text']
    Returns cleaned DataFrame.
    """
    df = df.copy()
    df.dropna(subset=["text"], inplace=True)
    df["clean_text"] = df["text"].apply(clean_tweet)
    df = df[df["clean_text"].str.strip().str.len() > 0]

    label_map = {"Positive": 2, "Neutral": 1, "Negative": 0, "Irrelevant": 3}
    df["label"] = df["sentiment"].map(label_map)
    df.dropna(subset=["label"], inplace=True)
    df["label"] = df["label"].astype(int)

    return df


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv("data/twitter_training.csv", header=None)
    df.columns = ["id", "topic", "sentiment", "text"]
    print(f"Raw shape: {df.shape}")

    df_clean = preprocess_dataframe(df)
    print(f"Clean shape: {df_clean.shape}")
    print(df_clean["sentiment"].value_counts())

    df_clean.to_csv("data/twitter_training_clean.csv", index=False)
    print("\n✅ Saved to data/twitter_training_clean.csv")