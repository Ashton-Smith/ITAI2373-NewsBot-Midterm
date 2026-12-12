from langdetect import detect_langs, DetectorFactory
from transformers import MarianMTModel, MarianTokenizer
DetectorFactory.seed = 42

class MultilingualProcessor:
    """Language detection, translation and comparative analysis."""

    def __init__(self, enhancer, entity_mapper, summarizer):
        self.enhancer = enhancer
        self.entity_mapper = entity_mapper
        self.summarizer = summarizer
        self.models = {}
        self.tokenizers = {}

    def detect_language(self, text):
        try:
            results = detect_langs(text)
            return {
                "language": results[0].lang,
                "confidence": float(results[0].prob)
            }
        except Exception:
            return {
                "language": "unknown",
                "confidence": 0.0
            }

    def translate_text(self, text, target_language="en"):
        source = self.detect_language(text)["language"]

        if source == target_language:
            return text

        supported = [
            ("es", "en"), ("fr", "en"),
            ("en", "es"), ("en", "fr")
        ]

        if (source, target_language) not in supported:
            raise ValueError("Translation language pair not supported.")

        model_name = f"Helsinki-NLP/opus-mt-{source}-{target_language}"

        if model_name not in self.models:
            self.tokenizers[model_name] = MarianTokenizer.from_pretrained(
                model_name
            )
            self.models[model_name] = MarianMTModel.from_pretrained(
                model_name
            )

        tokenizer = self.tokenizers[model_name]
        model = self.models[model_name]

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        translated = model.generate(**inputs, max_new_tokens=512)

        return tokenizer.decode(
            translated[0],
            skip_special_tokens=True
        )

    def analyze_cross_lingual(self, articles_by_language):
        results = {}

        for language, articles in articles_by_language.items():
            translated = [
                self.translate_text(article)
                for article in articles
            ]

            results[language] = {
                "article_count": len(articles),
                "analysis": self.enhancer.generate_insights(translated)
            }

        return results

    def extract_cultural_context(self, text, source_language):
        translated = self.translate_text(text)
        entities = self.entity_mapper.extract_entities(translated)

        return {
            "source_language": source_language,
            "locations": [
                entity["entity"] for entity in entities
                if entity["type"] in ["GPE", "LOC"]
            ],
            "organizations": [
                entity["entity"] for entity in entities
                if entity["type"] == "ORG"
            ],
            "context": self.summarizer.summarize_article(translated)
        }
