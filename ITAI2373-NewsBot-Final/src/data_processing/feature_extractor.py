from sklearn.feature_extraction.text import TfidfVectorizer

def create_vectorizer():
    """Return the classification TF-IDF configuration."""
    return TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
