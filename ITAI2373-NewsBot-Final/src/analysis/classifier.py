import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

class AdvancedNewsClassifier:
    """News classification with confidence scoring."""

    def __init__(self):
        self.model = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=5000,
                stop_words="english",
                ngram_range=(1, 2)
            )),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            ))
        ])

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict_with_confidence(self, article_text):
        scores = self.model.predict_proba([article_text])[0]
        categories = self.model.classes_
        ranked = np.argsort(scores)[::-1]

        return {
            "category": categories[ranked[0]],
            "confidence": float(scores[ranked[0]]),
            "alternatives": {
                categories[i]: float(scores[i])
                for i in ranked[1:]
            }
        }

    def explain_prediction(self, article_text):
        vectorizer = self.model.named_steps["tfidf"]
        features = vectorizer.get_feature_names_out()
        values = vectorizer.transform([article_text]).toarray()[0]
        indices = np.argsort(values)[::-1][:5]

        return [
            features[i] for i in indices if values[i] > 0
        ]
