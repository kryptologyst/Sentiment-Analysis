import streamlit as st
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_data
from src.model import SentimentAnalyzer

st.set_page_config(page_title="Sentiment Analysis", page_icon="💬", layout="wide")
st.title("💬 Sentiment Analysis")
st.markdown("TF-IDF + Logistic Regression sentiment classifier on sample product reviews.")

X_train, X_test, y_train, y_test = load_data()

if st.button("Train & Evaluate", type="primary"):
    sa = SentimentAnalyzer()
    sa.fit(X_train, y_train)
    results = sa.evaluate(X_test, y_test)
    st.metric("Accuracy", f"{results['accuracy']:.2%}")
    st.subheader("Try Custom Text")
    user_input = st.text_area("Enter text:", "I love this product!")
    if user_input:
        pred = sa.predict([user_input])[0]
        proba = sa.model.predict_proba(sa.vectorizer.transform([user_input]))[0]
        st.write(f"Sentiment: **{'Positive' if pred == 1 else 'Negative'}** ({proba[1]:.2%} confidence)")
