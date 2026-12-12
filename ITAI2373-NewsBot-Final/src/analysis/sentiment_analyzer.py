import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

class SentimentEvolutionTracker:
    """Analyze sentiment and identify changes over time."""

    def __init__(self):
        nltk.download("vader_lexicon", quiet=True)
        self.analyzer = SentimentIntensityAnalyzer()

    def analyze_sentiment(self, article_text):
        scores = self.analyzer.polarity_scores(article_text)
        compound = scores["compound"]

        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"

        return {
            "sentiment": label,
            "compound": compound,
            "positive": scores["pos"],
            "negative": scores["neg"],
            "neutral": scores["neu"]
        }

    def track_sentiment_over_time(self, articles_with_dates):
        df = pd.DataFrame(articles_with_dates)
        df["date"] = pd.to_datetime(df["date"])
        df["sentiment_score"] = df["text"].apply(
            lambda text: self.analyze_sentiment(text)["compound"]
        )

        return df.groupby("date")["sentiment_score"].mean()

    def detect_sentiment_anomalies(self, sentiment_timeline):
        mean = sentiment_timeline.mean()
        std = sentiment_timeline.std()

        if pd.isna(std) or std == 0:
            return sentiment_timeline.iloc[0:0]

        return sentiment_timeline[
            abs(sentiment_timeline - mean) > 2 * std
        ]
