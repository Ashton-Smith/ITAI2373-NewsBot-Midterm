import unittest
from src.analysis.classifier import AdvancedNewsClassifier

class ClassificationTests(unittest.TestCase):
    def test_prediction(self):
        model = AdvancedNewsClassifier()
        model.train(["space rocket", "space orbit", "baseball team", "baseball game"], ["space", "space", "sport", "sport"])
        result = model.predict_with_confidence("space rocket")
        self.assertEqual(result["category"], "space")
        self.assertGreater(result["confidence"], 0)
