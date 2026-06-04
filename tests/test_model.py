import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import SentimentAnalyzer


class TestSentiment:
    def test_fit_predict(self):
        sa = SentimentAnalyzer()
        texts, labels = sa.get_sample_data()
        sa.fit(texts, labels)
        pred = sa.predict(["I love this"])
        assert pred[0] in [0, 1]

    def test_accuracy(self):
        sa = SentimentAnalyzer()
        texts, labels = sa.get_sample_data()
        sa.fit(texts, labels)
        results = sa.evaluate(texts, labels)
        assert results["accuracy"] > 0.7
