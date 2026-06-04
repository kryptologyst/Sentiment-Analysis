import typer
import sys
from loguru import logger

from .config import settings
from .data import load_data
from .model import SentimentAnalyzer

app = typer.Typer(help="Sentiment Analysis CLI")
logger.remove()
logger.add(sys.stderr, level=settings.log_level)


@app.command()
def analyze():
    logger.info("Training sentiment analyzer...")
    X_train, X_test, y_train, y_test = load_data()
    sa = SentimentAnalyzer()
    sa.fit(X_train, y_train)
    results = sa.evaluate(X_test, y_test)
    logger.info(f"Accuracy: {results['accuracy']:.2%}")
    for text in ["I love this amazing product", "This is terrible and awful"]:
        pred = sa.predict([text])[0]
        logger.info(f"  '{text}' → {'positive' if pred == 1 else 'negative'}")
    logger.success("Done!")


if __name__ == "__main__":
    app()
