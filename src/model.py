import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from loguru import logger


class SentimentAnalyzer:
    def __init__(self, random_state: int = 42):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        self.model = LogisticRegression(random_state=random_state, max_iter=1000)
        self.class_names_: list = ["negative", "positive"]

    def fit(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
        logger.info(f"Sentiment model fitted: {X.shape[1]} features")
        return self

    def predict(self, texts):
        X = self.vectorizer.transform(texts)
        return self.model.predict(X)

    def evaluate(self, texts, labels):
        y_pred = self.predict(texts)
        return {
            "accuracy": float(accuracy_score(labels, y_pred)),
            "report": classification_report(labels, y_pred, target_names=self.class_names_, output_dict=True),
        }

    def get_sample_data(self):
        texts = [
            "I love this product, it is amazing and wonderful",
            "Great quality, highly recommend this to everyone",
            "This is the best thing I have ever bought",
            "I am very happy with my purchase, excellent service",
            "Fantastic experience, will buy again",
            "Terrible product, complete waste of money",
            "Very disappointed with the quality, do not buy",
            "This is awful, I hate it so much",
            "Poor customer service, never buying again",
            "Worst experience ever, totally useless",
            "Pretty good overall, satisfied with it",
            "Not bad, but could be better I suppose",
            "It works fine, nothing special though",
            "Decent product for the price I paid",
            "Absolutely horrible, I regret buying this",
        ]
        labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0])
        return texts, labels
