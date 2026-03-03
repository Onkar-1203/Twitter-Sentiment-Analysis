"""
app.py - Streamlit Dashboard for Twitter Sentiment Analysis
Run: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from collections import Counter

# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tweet Sentiment Analyzer",
    page_icon="🐦",
    layout="wide",
)

API_URL = "http://localhost:8000"
COLORS = {"Positive": "#22c55e", "Negative": "#ef4444", "Neutral": "#f59e0b", "Irrelevant": "#6b7280"}
EMOJIS = {"Positive": "😊", "Negative": "😠", "Neutral": "😐", "Irrelevant": "🔇"}

# ── Session State ─────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🐦 Sentiment Analyzer")
    st.markdown("---")
    mode = st.radio("Choose Mode", ["Single Tweet", "Batch Analysis", "Dataset Explorer"])
    st.markdown("---")

    # API Status
    st.subheader("API Status")
    try:
        resp = requests.get(f"{API_URL}/health", timeout=2)
        if resp.status_code == 200:
            info = resp.json()
            st.success(f"✅ API Online")
            st.caption(f"Model: {info.get('model_name', 'N/A')}")
        else:
            st.error("❌ API Error")
    except Exception:
        st.error("❌ API Offline")
        st.caption("Run: uvicorn api:app --port 8000")

    # Model Metrics
    try:
        resp = requests.get(f"{API_URL}/model/info", timeout=2)
        if resp.status_code == 200:
            meta = resp.json()
            st.markdown("---")
            st.subheader("Model Metrics")
            st.metric("Accuracy", f"{float(meta.get('accuracy', 0)):.2%}")
            st.metric("F1 Score", f"{float(meta.get('f1_weighted', 0)):.2%}")
    except Exception:
        pass

    if st.session_state.history:
        st.markdown("---")
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════
# MODE 1 — Single Tweet
# ══════════════════════════════════════════════════════════════════════════
if mode == "Single Tweet":
    st.title("💬 Single Tweet Analysis")
    st.markdown("Enter a tweet below and click **Analyze** to get its sentiment.")
    st.markdown("---")

    tweet_text = st.text_area("Tweet Text", placeholder="e.g. I love this product so much!", height=120)

    st.markdown("**Try an example:**")
    col1, col2, col3, col4 = st.columns(4)
    if col1.button("😊 Positive"):
        tweet_text = "I absolutely love this! Best purchase ever."
    if col2.button("😠 Negative"):
        tweet_text = "This is terrible, worst product I've ever bought."
    if col3.button("😐 Neutral"):
        tweet_text = "Just had lunch. It was okay I guess."
    if col4.button("🔇 Irrelevant"):
        tweet_text = "The weather forecast shows rain in New York tomorrow."

    st.markdown("")
    analyze = st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True)

    if analyze and tweet_text and tweet_text.strip():
        with st.spinner("Analyzing..."):
            try:
                resp = requests.post(f"{API_URL}/predict", json={"text": tweet_text}, timeout=5)
                result = resp.json()
                sentiment = result["sentiment"]
                emoji = result["emoji"]
                color = result["color"]
                scores = result["confidence_scores"]

                st.markdown("---")
                st.subheader("Result")

                c1, c2, c3 = st.columns(3)
                c1.metric("Sentiment", f"{emoji} {sentiment}")
                c2.metric("Confidence", f"{max(scores.values()):.1%}")
                c3.metric("Time", f"{result['processing_time_ms']}ms")

                st.markdown("#### Confidence Scores")
                score_df = pd.DataFrame(list(scores.items()), columns=["Sentiment", "Score"])
                fig = px.bar(
                    score_df, x="Sentiment", y="Score",
                    color="Sentiment", color_discrete_map=COLORS,
                    text=score_df["Score"].map(lambda x: f"{x:.1%}"),
                    height=300,
                )
                fig.update_traces(textposition="outside")
                fig.update_layout(showlegend=False, yaxis_range=[0, 1])
                st.plotly_chart(fig, use_container_width=True)

                with st.expander("🔍 See preprocessing details"):
                    st.write(f"**Original:** {result['original_text']}")
                    st.code(result['clean_text'], language=None)

                st.session_state.history.append(result)

            except Exception as e:
                st.error(f"Error: {e}. Is the API running on port 8000?")

    # History
    if st.session_state.history:
        st.markdown("---")
        st.subheader("🕒 Recent Predictions")
        rows = []
        for h in reversed(st.session_state.history[-10:]):
            rows.append({
                "Tweet": h["original_text"][:70],
                "Sentiment": h["emoji"] + " " + h["sentiment"],
                "Confidence": f"{max(h['confidence_scores'].values()):.1%}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════
# MODE 2 — Batch Analysis
# ══════════════════════════════════════════════════════════════════════════
elif mode == "Batch Analysis":
    st.title("📋 Batch Tweet Analysis")
    st.markdown("Analyze up to **100 tweets** at once.")
    st.markdown("---")

    input_method = st.radio("Input Method", ["Type tweets", "Upload file"])

    batch_text = ""
    if input_method == "Type tweets":
        batch_text = st.text_area(
            "Enter tweets (one per line)",
            height=200,
            placeholder="I love this product!\nThis is terrible.\nJust another ordinary day.\nThe sky is blue.",
        )
    else:
        uploaded = st.file_uploader("Upload CSV or TXT", type=["csv", "txt"])
        if uploaded:
            if uploaded.name.endswith(".csv"):
                df_up = pd.read_csv(uploaded)
                text_col = st.selectbox("Select the tweet column", df_up.columns)
                batch_text = "\n".join(df_up[text_col].dropna().astype(str).tolist()[:100])
                st.success(f"Loaded {len(batch_text.splitlines())} tweets")
            else:
                batch_text = uploaded.read().decode("utf-8")

    if st.button("🚀 Analyze All", type="primary", use_container_width=True) and batch_text.strip():
        tweets = [t.strip() for t in batch_text.strip().split("\n") if t.strip()]
        if len(tweets) > 100:
            st.warning("Limiting to first 100 tweets.")
            tweets = tweets[:100]

        with st.spinner(f"Analyzing {len(tweets)} tweets..."):
            try:
                resp = requests.post(f"{API_URL}/predict/batch", json={"tweets": tweets}, timeout=30)
                data = resp.json()
                dist = data["distribution"]

                st.markdown("---")
                st.subheader("Results")

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total", data["total"])
                c2.metric("😊 Positive", dist.get("Positive", 0))
                c3.metric("😠 Negative", dist.get("Negative", 0))
                c4.metric("😐 Neutral", dist.get("Neutral", 0))

                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("#### Sentiment Distribution")
                    pie_df = pd.DataFrame(list(dist.items()), columns=["Sentiment", "Count"])
                    fig_pie = px.pie(pie_df, values="Count", names="Sentiment",
                                    color="Sentiment", color_discrete_map=COLORS, hole=0.4)
                    st.plotly_chart(fig_pie, use_container_width=True)

                with col_b:
                    st.markdown("#### Confidence Histogram")
                    conf_vals = [max(r["confidence_scores"].values()) for r in data["results"]]
                    fig_hist = px.histogram(x=conf_vals, nbins=20,
                                           labels={"x": "Confidence", "y": "Count"},
                                           color_discrete_sequence=["#1d9bf0"])
                    st.plotly_chart(fig_hist, use_container_width=True)

                st.markdown("#### All Results")
                results_df = pd.DataFrame([{
                    "Tweet": r["original_text"][:70],
                    "Sentiment": r["emoji"] + " " + r["sentiment"],
                    "Confidence": f"{max(r['confidence_scores'].values()):.1%}",
                    "Time (ms)": r["processing_time_ms"],
                } for r in data["results"]])
                st.dataframe(results_df, use_container_width=True, hide_index=True)

                csv = results_df.to_csv(index=False)
                st.download_button("⬇️ Download Results as CSV", csv, "sentiment_results.csv", "text/csv")

            except Exception as e:
                st.error(f"Error: {e}")

# ══════════════════════════════════════════════════════════════════════════
# MODE 3 — Dataset Explorer
# ══════════════════════════════════════════════════════════════════════════
elif mode == "Dataset Explorer":
    st.title("📊 Dataset Explorer")
    st.markdown("Upload your training CSV to explore the data visually.")
    st.markdown("---")

    uploaded_ds = st.file_uploader("Upload twitter_training.csv", type=["csv"])
    if uploaded_ds:
        df = pd.read_csv(uploaded_ds, header=None)
        df.columns = ["id", "topic", "sentiment", "text"]
        df.dropna(subset=["text"], inplace=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Tweets", f"{len(df):,}")
        c2.metric("Unique Topics", df["topic"].nunique())
        c3.metric("Avg Length", f"{df['text'].str.len().mean():.0f} chars")
        c4.metric("Classes", df["sentiment"].nunique())

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Sentiment Distribution")
            dist = df["sentiment"].value_counts().reset_index()
            dist.columns = ["Sentiment", "Count"]
            fig1 = px.bar(dist, x="Sentiment", y="Count", color="Sentiment",
                          color_discrete_map=COLORS, text="Count")
            fig1.update_layout(showlegend=False)
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            st.markdown("#### Top 10 Topics by Volume")
            top_topics = df["topic"].value_counts().head(10).reset_index()
            top_topics.columns = ["Topic", "Count"]
            fig2 = px.bar(top_topics, x="Count", y="Topic", orientation="h",
                          color="Count", color_continuous_scale="Blues")
            fig2.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### Sentiment Breakdown by Topic")
        all_topics = sorted(df["topic"].unique())
        selected = st.multiselect("Select topics to compare", all_topics, default=all_topics[:6])
        if selected:
            topic_sent = df[df["topic"].isin(selected)].groupby(["topic", "sentiment"]).size().reset_index(name="count")
            fig3 = px.bar(topic_sent, x="topic", y="count", color="sentiment",
                          color_discrete_map=COLORS, barmode="group")
            st.plotly_chart(fig3, use_container_width=True)

        with st.expander("📋 View Sample Data (20 rows)"):
            st.dataframe(df.sample(min(20, len(df))), use_container_width=True, hide_index=True)
    else:
        st.info("👆 Upload your `twitter_training.csv` file above to get started.")