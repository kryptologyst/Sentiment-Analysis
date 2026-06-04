import numpy as np
from sklearn.model_selection import train_test_split
from loguru import logger

def load_data():
    from .model import SentimentAnalyzer
    sa = SentimentAnalyzer()
    texts, labels = sa.get_sample_data()
    X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.3, random_state=42, stratify=labels)
    logger.info(f"Sentiment data: {len(X_train)} train, {len(X_test)} test")
    return X_train, X_test, y_train, y_test
