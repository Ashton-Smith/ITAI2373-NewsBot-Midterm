import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

class SemanticSearchEngine:
    """Search and group articles using semantic embeddings."""

    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.articles = []
        self.embeddings = None

    def encode_documents(self, documents):
        return self.model.encode(
            documents,
            normalize_embeddings=True
        )

    def index_articles(self, articles):
        self.articles = list(articles)
        self.embeddings = self.encode_documents(self.articles)

    def find_similar_articles(self, query_article, top_k=5):
        if not self.articles:
            return []

        query = self.encode_documents([query_article])

        scores = cosine_similarity(
            query, self.embeddings
        )[0]

        indices = np.argsort(scores)[::-1][:top_k]

        return [
            {
                "article": self.articles[i],
                "similarity": float(scores[i])
            }
            for i in indices
        ]

    def semantic_search(self, query_text, article_database):
        self.index_articles(article_database)
        return self.find_similar_articles(query_text)

    def cluster_similar_content(self, articles):
        if not articles:
            return {}

        embeddings = self.encode_documents(articles)

        model = KMeans(
            n_clusters=min(3, len(articles)),
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(embeddings)
        groups = {}

        for article, label in zip(articles, labels):
            groups.setdefault(int(label), []).append(article)

        return groups
