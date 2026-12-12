from collections import Counter

class ContentEnhancer:
    """Generate article insights and identify information gaps."""

    def __init__(self, summarizer, sentiment_tracker, entity_mapper):
        self.summarizer = summarizer
        self.sentiment = sentiment_tracker
        self.entities = entity_mapper

    def enhance_article(self, article_text):
        return {
            "summary": self.summarizer.summarize_article(
                article_text
            ),
            "sentiment": self.sentiment.analyze_sentiment(
                article_text
            ),
            "key_entities": self.entities.extract_entities(
                article_text
            ),
            "word_count": len(article_text.split())
        }

    def generate_insights(self, articles):
        sentiments = Counter()
        entities = Counter()

        for article in articles:
            result = self.enhance_article(article)
            sentiments[result["sentiment"]["sentiment"]] += 1

            for entity in result["key_entities"]:
                entities[entity["entity"]] += 1

        return {
            "articles_analyzed": len(articles),
            "sentiment_distribution": dict(sentiments),
            "frequently_mentioned_entities": entities.most_common(10),
            "combined_summary": self.summarizer.summarize_multiple_articles(
                articles
            )
        }

    def detect_information_gaps(self, articles, topic):
        relevant = [
            article for article in articles
            if topic.lower() in article.lower()
        ]

        combined = " ".join(relevant)
        entities = self.entities.extract_entities(combined)
        entity_types = {entity["type"] for entity in entities}

        gaps = []

        for label, description in [
            ("DATE", "Dates and timelines"),
            ("PERSON", "Individual perspectives"),
            ("ORG", "Organizational involvement"),
            ("GPE", "Geographic context")
        ]:
            if label not in entity_types:
                gaps.append(description)

        return {
            "topic": topic,
            "matching_articles": len(relevant),
            "potential_information_gaps": gaps
        }

    def cross_reference_facts(self, article_text):
        return {
            "entities_to_verify": self.entities.extract_entities(
                article_text
            ),
            "verification_status": "External verification required"
        }
