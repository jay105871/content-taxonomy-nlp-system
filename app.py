import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.decomposition import LatentDirichletAllocation

import matplotlib.pyplot as plt

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(page_title="NLP Content Intelligence", layout="wide")

st.title("🧠 Content Taxonomy & NLP Intelligence System")

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_json("data/news.json", lines=True)
df = df[["category", "headline"]].dropna()

# -------------------------
# SIDEBAR FILTER
# -------------------------
st.sidebar.header("Filters")

selected_category = st.sidebar.selectbox(
    "Filter by Category",
    ["All"] + sorted(df["category"].unique().tolist())
)

df_filtered = df.copy()

if selected_category != "All":
    df_filtered = df[df["category"] == selected_category]

st.sidebar.write("Rows:", len(df))

# -------------------------
# KPI METRICS
# -------------------------
col1, col2 = st.columns(2)

col1.metric("Total Articles", len(df_filtered))
col2.metric("Unique Categories", df_filtered["category"].nunique())

st.divider()

# -------------------------
# NLP CLASSIFIER
# -------------------------
X = df["headline"]
y = df["category"]

vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

# -------------------------
# TABS (UI STRUCTURE)
# -------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Data",
    "🤖 Predictions",
    "📈 Visuals",
    "🧠 Topics"
])

# -------------------------
# TAB 1 - DATA
# -------------------------
with tab1:
    st.subheader("Sample Data")
    st.dataframe(df_filtered.head(50), use_container_width=True)

# -------------------------
# TAB 2 - MODEL
# -------------------------
with tab2:
    st.subheader("Model Performance")
    st.write(f"Accuracy: {accuracy:.2f}")

    st.subheader("Try Your Own Text")

    user_input = st.text_input("Enter text")

    if user_input:
        vec = vectorizer.transform([user_input])
        prediction = model.predict(vec)[0]
        st.success(f"Predicted Category: {prediction}")

# -------------------------
# TAB 3 - VISUALS
# -------------------------
with tab3:
    st.subheader("Category Distribution")

    category_counts = df_filtered["category"].value_counts()

    fig1, ax1 = plt.subplots()
    category_counts.head(10).plot(kind="bar", ax=ax1)
    ax1.set_ylabel("Count")
    st.pyplot(fig1)

# -------------------------
# TAB 4 - TOPIC MODELING 🔥
# -------------------------
with tab4:
    st.subheader("Topic Modeling (LDA)")

    count_vectorizer = CountVectorizer(stop_words="english", max_features=2000)
    X_counts = count_vectorizer.fit_transform(df["headline"])

    lda = LatentDirichletAllocation(n_components=5, random_state=42)
    lda.fit(X_counts)

    words = count_vectorizer.get_feature_names_out()

    for i, topic in enumerate(lda.components_):
        st.write(f"**Topic {i+1}**:")
        top_words = [words[i] for i in topic.argsort()[-10:]]
        st.write(", ".join(top_words))