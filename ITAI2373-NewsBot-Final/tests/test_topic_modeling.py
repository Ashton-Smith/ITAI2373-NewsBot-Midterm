import unittest
from src.analysis.topic_modeler import TopicDiscoveryEngine

class TopicTests(unittest.TestCase):
    def test_topics(self):
        for method in ("lda", "nmf"):
            engine = TopicDiscoveryEngine(2, method)
            self.assertEqual(engine.fit_topics(["space rocket orbit", "baseball team game", "space planet orbit"]).shape, (3, 2))
            self.assertTrue(engine.get_topic_words(0))
