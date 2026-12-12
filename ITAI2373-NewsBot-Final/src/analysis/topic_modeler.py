import pandas as pd
import plotly.express as px
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF

class TopicDiscoveryEngine:
    """Discover topics and track content trends."""

    def __init__(self, n_topics=5, method="lda"):
        self.n_topics = n_topics
        self.method = method.lower()

        if self.method == "lda":
            self.vectorizer = CountVectorizer(
                stop_words="english",
                max_features=5000
            )
            self.model = LatentDirichletAllocation(
                n_components=n_topics,
                random_state=42
            )
        elif self.method == "nmf":
            self.vectorizer = TfidfVectorizer(
                stop_words="english",
                max_features=5000
            )
            self.model = NMF(
                n_components=n_topics,
                random_state=42
            )
        else:
            raise ValueError("Choose lda or nmf.")

    def fit_topics(self, documents):
        matrix = self.vectorizer.fit_transform(documents)
        return self.model.fit_transform(matrix)

    def get_topic_words(self, topic_id, n_words=10):
        words = self.vectorizer.get_feature_names_out()
        indices = self.model.components_[topic_id].argsort()
        return [words[i] for i in indices[-n_words:][::-1]]

    def get_article_topics(self, article_text):
        matrix = self.vectorizer.transform([article_text])
        scores = self.model.transform(matrix)[0]
        if scores.sum() > 0:
            scores = scores / scores.sum()
        return {
            f"Topic {i + 1}": float(score)
            for i, score in enumerate(scores)
        }

    def track_topic_trends(self, articles_with_dates):
        df = pd.DataFrame(articles_with_dates)
        df["date"] = pd.to_datetime(df["date"])
        distributions = pd.DataFrame([
            self.get_article_topics(text)
            for text in df["text"]
        ])
        distributions["date"] = df["date"]
        return distributions.groupby("date").mean()

    def visualize_topics(self):
        rows = []
        words = self.vectorizer.get_feature_names_out()

        for i, component in enumerate(self.model.components_):
            for j in component.argsort()[-10:][::-1]:
                rows.append({
                    "Topic": f"Topic {i + 1}",
                    "Word": words[j],
                    "Weight": component[j]
                })

        fig = px.bar(
            pd.DataFrame(rows),
            x="Word",
            y="Weight",
            color="Topic",
            facet_col="Topic",
            facet_col_wrap=2,
            title="Discovered News Topics"
        )
        fig.show()
