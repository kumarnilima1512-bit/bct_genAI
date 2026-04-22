import streamlit as st
import pandas as pd
import re
import random
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="SEO Title Generator",
    page_icon="🚀",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
    <style>
    /* App Background */
    .stApp {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        color: white;
    }

    /* Title */
    h1 {
        color: #00ffcc !important;
        text-shadow: 2px 2px 10px rgba(0,255,204,0.3);
        text-align: center;
    }

    /* Subtitle */
    .stMarkdown p {
        text-align: center;
        color: #cbd5e1;
    }

    /* Text Area */
    textarea {
        background-color: #111827 !important;
        color: white !important;
        border-radius: 10px !important;
    }

    /* Button */
    div.stButton > button {
        background: linear-gradient(90deg, #00ffcc, #3b82f6);
        color: black;
        font-weight: bold;
        border-radius: 10px;
        padding: 10px 20px;
        border: none;
        transition: 0.3s;
        width: 100%;
    }

    div.stButton > button:hover {
        transform: scale(1.03);
        box-shadow: 0px 0px 15px #00ffcc;
    }

    /* Success Box */
    .stSuccess {
        background-color: #064e3b;
        border-radius: 10px;
    }

    /* Info Box */
    .stInfo {
        background-color: #1e3a8a;
        border-radius: 10px;
    }

    /* Warning Box */
    .stWarning {
        background-color: #7c2d12;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("<h1>🚀 SEO Blog Title Generator</h1>", unsafe_allow_html=True)
st.markdown("Generate **AI-powered SEO-friendly blog titles** using TF-IDF keyword extraction")

# ---------------- LOAD DATA ----------------
df = pd.read_csv('bbc_news.csv')
df = df[['title']].dropna()
df['title'] = df['title'].str.lower()

def clean(text):
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

df['title'] = df['title'].apply(clean)

X = df['title']

vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1,2),
    max_df=0.85,
    min_df=2
)

vectorizer.fit(X)

# ---------------- FUNCTIONS ----------------
def extract_keywords(text):
    vec = vectorizer.transform([text])

    feature_names = vectorizer.get_feature_names_out()
    scores = vec.toarray().flatten()

    top_idx = scores.argsort()[::-1][:5]

    keywords = [
        feature_names[i]
        for i in top_idx
        if scores[i] > 0
    ]

    return " ".join(keywords[:5])

def generate_title(text):
    keywords = extract_keywords(text)

    if keywords.strip() == "":
        keywords = " ".join(text.split()[:3])

    templates = [
        "🔥 Ultimate Guide to {}",
        "🚀 Top Insights on {}",
        "⚡ Breaking: {} Explained",
        "📈 How {} is Changing the World",
        "💡 Amazing Facts About {}",
        "🔍 SEO Secrets of {}"
    ]

    return random.choice(templates).format(keywords)

# ---------------- UI ----------------
st.markdown("---")

text = st.text_area("✍️ Enter your blog content here:", height=150)

col1, col2 = st.columns(2)

with col1:
    generate = st.button("✨ Generate Title")

with col2:
    clear = st.button("🧹 Clear")

if clear:
    st.rerun()

if generate:
    if text.strip() != "":
        result = generate_title(text)

        st.markdown("### 🎯 Generated SEO Title")
        st.success(result)

        st.markdown("---")
        st.info("💡 Tip: Try longer and more descriptive blog content for better SEO titles")
    else:
        st.warning("⚠️ Please enter some text first")