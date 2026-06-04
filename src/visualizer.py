import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional
from loguru import logger


class SentimentVisualizer:
    @staticmethod
    def plot_confidence(probs, texts, save_path=None):
        plt.figure(figsize=(10, 5))
        pos_probs = probs[:, 1]
        colors = ["green" if p > 0.5 else "red" for p in pos_probs]
        plt.barh(range(len(texts)), pos_probs, color=colors)
        plt.axvline(0.5, color="gray", linestyle="--")
        plt.xlabel("Positive Probability"); plt.title("Sentiment Predictions")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
