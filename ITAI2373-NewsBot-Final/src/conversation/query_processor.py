import re

class ConversationalInterface:
    """Process natural language queries about news articles."""

    def __init__(self, newsbot_system):
        self.newsbot = newsbot_system
        self.history = []

    def classify_intent(self, user_query):
        query = user_query.lower()

        intents = {
            "summarize": ["summarize", "summary", "overview"],
            "compare": ["compare", "difference", "versus"],
            "analyze": ["sentiment", "analyze", "trend",
                        "positive", "negative", "neutral"],
            "explain": ["explain", "relationship", "connection"],
            "search": ["find", "search", "show", "articles"]
        }

        for intent, keywords in intents.items():
            if any(word in query for word in keywords):
                return intent

        return "search"

    def extract_query_entities(self, user_query):
        query = user_query.lower()

        sentiment = next(
            (word for word in ["positive", "negative", "neutral"]
             if word in query),
            None
        )

        return {
            "entities": self.newsbot.entity_mapper.extract_entities(user_query),
            "sentiment": sentiment
        }

    def process_query(self, user_query, conversation_context=None):
        if not user_query.strip():
            return {"error": "Please enter a valid query."}

        intent = self.classify_intent(user_query)
        parameters = self.extract_query_entities(user_query)

        search_query = user_query
        if self.history and re.search(
            r"\b(it|them|those|these)\b", user_query.lower()
        ):
            search_query = self.history[-1]["query"] + " " + user_query

        if conversation_context:
            search_query += " " + str(conversation_context)

        matches = self.newsbot.search_engine.find_similar_articles(search_query)
        articles = [match["article"] for match in matches]

        if parameters["sentiment"]:
            articles = [
                article for article in articles
                if self.newsbot.sentiment_tracker.analyze_sentiment(
                    article
                )["sentiment"].lower() == parameters["sentiment"]
            ]

        if intent == "summarize":
            response = self.newsbot.summarizer.summarize_multiple_articles(articles)
        elif intent == "analyze":
            response = self.newsbot.enhancer.generate_insights(articles)
        elif intent == "compare":
            response = [
                self.newsbot.enhancer.enhance_article(article)
                for article in articles[:2]
            ]
        elif intent == "explain":
            response = [
                self.newsbot.entity_mapper.extract_relationships(article)
                for article in articles
            ]
        else:
            response = articles

        result = {
            "query": user_query,
            "intent": intent,
            "parameters": parameters,
            "response": response
        }

        self.history.append(result)
        return result
