from collections import Counter
import spacy

class IntelligentSummarizer:
    """Generate extractive summaries and assess quality."""

    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")

    def summarize_article(self, article_text, summary_type="balanced"):
        doc = self.nlp(article_text)
        sentences = list(doc.sents)

        if not sentences:
            return ""

        limits = {"brief": 1, "balanced": 3, "detailed": 5}
        limit = limits.get(summary_type, 3)

        frequencies = Counter(
            token.lemma_.lower()
            for token in doc
            if not token.is_stop and token.is_alpha
        )

        scores = {}

        for i, sentence in enumerate(sentences):
            scores[i] = sum(
                frequencies[token.lemma_.lower()]
                for token in sentence
                if not token.is_stop and token.is_alpha
            ) / max(len(sentence), 1)

        selected = sorted(
            scores, key=scores.get, reverse=True
        )[:limit]

        return " ".join(
            sentences[i].text.strip()
            for i in sorted(selected)
        )

    def summarize_multiple_articles(self, articles, focus_topic=None):
        if focus_topic:
            articles = [
                article for article in articles
                if focus_topic.lower() in article.lower()
            ]

        return self.summarize_article(
            " ".join(articles), "detailed"
        )

    def generate_headlines(self, article_text):
        summary = self.summarize_article(article_text, "brief")
        return {
            "informative": " ".join(summary.split()[:12]),
            "short": " ".join(summary.split()[:7])
        }

    def assess_summary_quality(self, original_text, summary):
        original_words = set(original_text.lower().split())
        summary_words = set(summary.lower().split())

        overlap = len(original_words & summary_words)

        return {
            "word_coverage": overlap / max(len(original_words), 1),
            "compression_ratio": len(summary.split()) /
                max(len(original_text.split()), 1),
            "source_word_precision": overlap /
                max(len(summary_words), 1)
        }
