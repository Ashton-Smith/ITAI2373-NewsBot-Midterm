
"""Configuration settings for NewsBot 2.0."""

class NewsBot2Config:
    def __init__(self):
        self.random_state = 42
        self.test_size = 0.2
        self.max_features = 5000
        self.n_topics = 5
        self.max_text_length = 10000
        self.default_language = "en"
        self.confidence_threshold = 0.5
        self.data_path = "data/"
        self.model_path = "models/"
